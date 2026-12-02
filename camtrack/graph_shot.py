"""Project binding and cache helpers used by tracking and scene nodes."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .alignment import SceneAlignment
from .camera_gaps import INTERPOLATED_POSE, fill_camera_gaps
from .graph_types import Camera, Clip
from .i18n import Message
from .project import MANIFEST, ShotProject, check_cancel, project_asset_path, read_gray, with_observation_stats, write_json
from .scene_cubes import load_cubes


PROFILES = (("Полный расчёт", "full"), ("Быстрое превью", "preview"))
EDIT_SOURCES = (("Данные этой ноды", "node"), ("Сохранённые данные проекта", "project"))


_CACHE_VERSION = 1
_MEDIA_FIELDS = ("version", "title", "fps", "image_size", "frames", "source", "source_timecode",
                 "source_sample_aspect_ratio", "resampled")
_SCENE_EDITS = {"align_scene", "primitives"}


class _SharedFramesProject(ShotProject):
    def __init__(self, directory, data, frames_dir):
        super().__init__(directory, data)
        self._frames_dir = frames_dir

    @property
    def frames_dir(self):
        return self._frames_dir


def _stamp(*parts):
    return sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def _source_description(project):
    return str(Fraction(project.fps)), project.image_size, [frame["file_name"] for frame in project.frames]


def _media_key(project):
    return project.frames_dir.resolve(), _source_description(project)


def _require_same_shot(left, right):
    if _media_key(left.project) != _media_key(right.project):
        raise ValueError(Message("Подключённые данные относятся к разным шотам."))


def _require_covered(clip, covering):
    _require_same_shot(clip, covering)
    first, last = clip.project.tracking_range
    available_first, available_last = covering.project.tracking_range
    if first < available_first or last > available_last:
        raise ValueError(Message("Вход должен покрывать кадры {0}–{1}.", first + 1, last + 1))


def _require_decoded(clip):
    if clip.image_reader is not None:
        raise ValueError(Message("Для этой ноды подключите исходный футаж без преобразования изображения."))


def _require_original(clip):
    if clip.camera is not None:
        raise ValueError(Message("Для этой ноды подключите исходный футаж до коррекции оптики."))
    _require_decoded(clip)


def _project_with_range(project, bounds):
    project._checked_range(bounds)
    return _SharedFramesProject(project.directory, {**project.data, "tracking_range": list(bounds)}, project.frames_dir)


def _solution_key(solution, *, measured=False):
    signature = solution.get("graph_signature")
    if signature:
        interpolation = solution.get("pose_interpolation")
        if interpolation and not measured:
            return _stamp(solution.get("solve_token"), signature, "pose interpolation", interpolation)
        return _stamp(solution.get("solve_token"), signature)
    return _stamp(solution.get("solve_token"), solution.get("tracking_range"), solution.get("cameras"),
                  solution.get("frames"), solution.get("points"))


def _scene_key(camera):
    solution = camera.solution
    return _stamp(solution.get("solve_token") or _solution_key(solution), solution.get("summary", {}).get("profile"))


def _load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def edit_project(ctx, node, clip, camera=None, *, create=False) -> ShotProject:
    """Isolate drawing tools' writable data; keep their pixel coordinates on the source plate."""
    _require_decoded(clip)
    source = clip.project
    camera = clip.camera if camera is None else camera
    directory = ctx.node_dir(node.id) / "edits"
    scene_key = _scene_key(camera) if camera else None
    if scene_key and node.kind in _SCENE_EDITS:
        directory /= scene_key
    manifest = directory / MANIFEST
    read = manifest.is_file()
    data = _load_json(manifest) if read else {}
    if not isinstance(data, dict):
        raise ValueError(Message("Данные редактирования ноды повреждены."))
    frame_dir = source.frames_dir.resolve()
    root = ctx.project.directory.resolve()
    if frame_dir.is_relative_to(root):
        frame_dir = frame_dir.relative_to(root)
    source_key = _stamp(frame_dir.as_posix(), _source_description(source))
    if data.get("graph_source", source_key) != source_key:
        raise ValueError(Message("Эти правки ноды относятся к другому футажу."))
    data["graph_source"] = source_key
    data.update({key: source.data[key] for key in _MEDIA_FIELDS if key in source.data})
    data["tracking_range"] = list(source.tracking_range)
    workspace = data.get("workspace")
    workspace = workspace if isinstance(workspace, dict) else {}
    first, last = source.tracking_range
    requested = workspace.get("frame", first)
    frame = requested if type(requested) is int and first <= requested <= last else first
    data["workspace"] = {**workspace, "frame": frame, "profile": "full"}
    if scene_key != data.get("graph_scene_key"):
        data.pop("ignored_tracks", None)
    data["graph_scene_key"] = scene_key
    if camera:
        data["solve_token"] = camera.solution.get("solve_token")
        if node.kind != "align_scene" or not read:
            settings = camera.solution.get("graph_alignment_settings")
            if settings:
                data["scene_alignment"] = settings
            else:
                data.pop("scene_alignment", None)
        if node.kind != "primitives" or not read:
            data["test_cubes"] = [cube.record() for cube in camera.cubes]
    project = _SharedFramesProject(directory, data, source.frames_dir)
    if create:
        directory.mkdir(parents=True, exist_ok=True)
        if camera:
            solution = project._solution_timeline(camera.solution)
            write_json(project.solution_path(), project._model_paths(solution, relative=True))
        else:
            project.solution_path().unlink(missing_ok=True)
        project.save()
    return project


def _crop_camera(camera, clip):
    _require_same_shot(clip, camera.clip)
    first, last = clip.project.tracking_range
    available_first, available_last = camera.clip.project.tracking_range
    left, right = max(first, available_first), min(last, available_last)
    if left >= right:
        raise ValueError(Message("Диапазоны футажа и камеры не пересекаются на двух кадрах."))
    if (left, right) == (available_first, available_last):
        project = (clip.project if (left, right) == (first, last)
                   else _project_with_range(clip.project, (left, right)))
        return replace(camera, clip=Clip(project))
    project = _project_with_range(clip.project, (left, right))
    frames = [dict(row, **frame) for row, frame in zip(
        camera.solution["frames"][left - available_first:right - available_first + 1], project.tracking_frames(),
        strict=True)]
    solution = with_observation_stats(camera.solution, frames)
    solution.update(tracking_range=[left, right],
                    graph_signature=_stamp(_solution_key(camera.solution, measured=True), left, right))
    summary = solution["summary"]
    posed = sum(frame.get("world_from_camera") is not None for frame in frames)
    interpolated = sum(frame.get("pose_source") == INTERPOLATED_POSE for frame in frames)
    summary.update(registered_frames=posed - interpolated, total_frames=len(frames))
    if interpolated or "interpolated_frames" in summary:
        summary.update(posed_frames=posed, interpolated_frames=interpolated)
        if not any(frame.get("observations") for frame in frames):
            summary.update(median_error_px=None, p95_error_px=None)
    if not interpolated:
        solution.pop("pose_interpolation", None)
    return replace(camera, clip=Clip(project), solution=solution)


def _preview_choices(project, profile):
    if profile != "auto":
        return (profile == "preview",)
    workspace = project.data.get("workspace")
    active = workspace.get("profile") if isinstance(workspace, dict) else None
    preview = active == "preview"
    return preview, not preview


def _legacy_profile(project, profile):
    choices = _preview_choices(project, profile)
    return next((preview for preview in choices if project.solution_path(preview).is_file()), choices[0])


def _legacy_camera(project, profile="auto", *, required=True):
    for preview in _preview_choices(project, profile):
        if not project.solution_path(preview).is_file():
            continue
        solution = fill_camera_gaps(project.load_solution(preview=preview))
        clip = Clip(_project_with_range(project, tuple(solution["tracking_range"])))
        state = project.data.get("preview", {}) if preview else project.data
        points = {row["id"]: row for row in solution.get("points", ())}
        if not state.get("solve_token") or state["solve_token"] == solution.get("solve_token"):
            settings = state.get("scene_alignment")
            alignment = SceneAlignment.from_settings(settings, points) if settings else None
            cubes = tuple(load_cubes(state, points))
        else:
            settings = alignment = None
            cubes = ()
        solution = {**solution, "graph_signature": _stamp("imported camera", _file_stamp(project.solution_path(preview))),
                    "graph_alignment_settings": settings}
        return Camera(clip, solution, alignment, cubes)
    if required:
        raise ValueError(Message("В этом проекте нет сохранённого решения камеры для выбранного профиля."))


def _file_stamp(path):
    stat = path.stat()
    return path.name, stat.st_size, stat.st_mtime_ns


def _footage_stamp(clip):
    project = clip.project
    return project.fps, project.image_size, project.tracking_range, [
        _file_stamp(project.frame_path(frame["plate_index"])) for frame in project.tracking_frames()]


def _cache(ctx, node, signature, label, compute, *, valid=lambda _: True, aliases=()):
    cache = ctx.node_dir(node.id) / "cache"
    path = cache / (signature + ".json")
    for candidate in (path, *(cache / (alias + ".json") for alias in aliases)):
        if not candidate.is_file():
            continue
        try:
            value = _load_json(candidate)
            if valid(value):
                return value
        except (OSError, TypeError, KeyError, AttributeError, ValueError):
            pass
    if not ctx.execute:
        raise ValueError(Message("Сначала выполните ноду «{0}».", Message(label)))
    check_cancel(ctx.cancel)
    cache.mkdir(parents=True, exist_ok=True)
    value = compute(cache)
    check_cancel(ctx.cancel)
    write_json(path, value)
    return value


def read_tracking_mask(mask, index):
    """Read a graph tracking mask using the solver's 255=keep convention."""
    project = mask.clip.project
    first, last = project.tracking_range
    if not first <= index <= last:
        raise ValueError(Message("Кадр {0} находится за границами отрезка · {1}–{2}.", index + 1, first + 1, last + 1))
    path = mask.directory / (project.frames[index]["file_name"] + ".png")
    if not path.is_file():
        return np.full(project.image_size[::-1], 255, dtype=np.uint8)
    pixels = read_gray(path)
    if pixels.shape != project.image_size[::-1]:
        raise ValueError(Message("Размер маски {0} не совпадает с кадром.", path.name))
    return pixels


def _path_fields(project, value, *, relative):
    output = dict(value)
    for key in ("ply", "metadata", "log", "preview", "sky_masks"):
        if not output.get(key):
            continue
        path = Path(output[key])
        if relative and path.is_absolute() and path.is_relative_to(project.directory):
            output[key] = path.relative_to(project.directory).as_posix()
        elif not relative:
            output[key] = str(project_asset_path(project.directory, output[key]))
    return output


def _effective_masks(camera):
    masks = camera.solution.get("effective_masks_dir")
    path = Path(masks) if masks else None
    return path if path is not None and path.is_dir() else None


def evaluate_shot(ctx, node, inputs):
    from .node_catalog import CATALOG

    check_cancel(ctx.cancel)
    return CATALOG[node.kind].evaluate(ctx, node, inputs)
