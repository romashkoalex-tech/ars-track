"""Solve a calibrated 3D camera from the connected footage, masks and manual tracks."""

from pathlib import Path
from time import monotonic
from uuid import uuid4

from ..camera_gaps import DEFAULT_MAX_POSE_GAP, INTERPOLATED_POSE, MAX_POSE_GAP, fill_camera_gaps
from ..camera_stabilize import stabilize_recovered_camera
from ..graph_shot import (
    PROFILES, _CACHE_VERSION, _cache, _file_stamp, _footage_stamp, _load_json, _require_covered,
    _require_original, _require_same_shot, _stamp,
)
from ..graph_types import Camera
from ..i18n import Message
from ..local_tools import find_colmap
from ..preview import DEFAULT_QUALITY, PREVIEW_LEVELS
from ..project import report
from ..solver import CAMERA_MODELS, TrackingOverrides, load_recovered_camera, recover_camera_model, solve_shot
from ..spatial_tracks import refine_camera_with_tracks
from ..node_api import boolean, CAMERA, choice, IMAGE, MASK, NodeSpec, NodeType, number, optional, TRACKS


_SHOT_METADATA = ("source", "source_timecode", "source_sample_aspect_ratio", "resampled")
_FULL_SOLVE_REVISION = 2
_ADVANCED_ONLY = ("advanced", True)
_COLMAP_INT_MAX = 2_147_483_647
_ADVANCED_OPTIONS = (
    number("max_features", 0, 0, _COLMAP_INT_MAX, "Макс. SIFT-точек на кадр",
           visible_when=_ADVANCED_ONLY, step=500, special_value_text="Авто"),
    number("max_matches", 0, 0, _COLMAP_INT_MAX, "Макс. совпадений на пару",
           visible_when=_ADVANCED_ONLY, step=1024, special_value_text="Авто"),
    number("match_overlap", 0, 0, _COLMAP_INT_MAX, "Соседние кадры для сопоставления",
           visible_when=_ADVANCED_ONLY, special_value_text="Авто"),
    number("sift_peak_threshold", 0., 0., 1., "Порог контраста SIFT",
           visible_when=_ADVANCED_ONLY, decimals=6, step=.001, special_value_text="Авто"),
    number("sift_match_ratio", 0., 0., 1., "Порог отношения Лоу",
           visible_when=_ADVANCED_ONLY, decimals=3, step=.02, special_value_text="Авто"),
    boolean("guided_matching", False, "Сопоставление с учётом геометрии", visible_when=_ADVANCED_ONLY),
)


def _selected_masks(clip, mask):
    if mask is None:
        return None, []
    _require_covered(clip, mask.clip)
    directory = mask.directory
    stamps = [_file_stamp(path) for frame in clip.project.tracking_frames()
              if (path := directory / (frame["file_name"] + ".png")).is_file()]
    return (directory if directory.is_dir() else None), stamps


def _previous_solution(cache, keys, project):
    for key in keys:
        try:
            value = _load_json(cache / (key + ".json"))
            if value.get("graph_signature") == key:
                return project._solution_timeline(value)
        except (OSError, AttributeError, IndexError, KeyError, TypeError, ValueError):
            continue
    return None


def _saved_native_model(cache, solution):
    model_path = solution.get("colmap_binary_dir")
    if not model_path:
        return None
    camera_dir = (cache / "camera").resolve()
    model = Path(model_path).resolve()
    if not model.is_relative_to(camera_dir) or not (model / "images.bin").is_file():
        return None
    saved = solution.get("colmap_feature_database")
    if saved:
        database = Path(saved).resolve()
        if database.is_relative_to(camera_dir) and database.is_file():
            return model, database
        return None
    for parent in (model, *model.parents):
        if not parent.is_relative_to(camera_dir):
            break
        database = parent / "features.db"
        if database.is_file():
            return model, database
    return None


def _complete(solution):
    return all(frame.get("world_from_camera") is not None and frame.get("pose_source") != INTERPOLATED_POSE
               for frame in solution["frames"])


def _recover_previous(ctx, clip, cache, previous, *, tool, use_gpu, overrides, masks_dir):
    project = clip.project
    frames = project.tracking_frames()
    try:
        resolved = ctx.project._model_paths(previous, relative=False)
        native = _saved_native_model(cache, resolved)
        if native is None:
            return None
        model, database = native
        recovery = recover_camera_model(
            colmap=tool, database=database, model=model, frames_dir=project.frames_dir,
            names=[frame["file_name"] for frame in frames], work_dir=cache / "camera",
            masks_dir=resolved.get("effective_masks_dir") or masks_dir,
            use_gpu=use_gpu, tracking_overrides=overrides, progress=ctx.progress, cancel=ctx.cancel,
        )
        if not recovery.recovered_names:
            return previous
        result = load_recovered_camera(
            recovery, colmap=tool, size=project.image_size, frames=frames,
            backend=previous.get("summary", {}).get("backend") or ("gpu" if use_gpu else "cpu"),
            work_dir=recovery.model.parent, progress=ctx.progress, cancel=ctx.cancel,
            live=ctx.progress if ctx.live else None,
        )
    except InterruptedError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        report(ctx.progress, Message("Повторная регистрация сохранённой камеры завершилась ошибкой · {0}", error))
        return None
    return {**resolved, **result, "summary": {**previous.get("summary", {}), **result["summary"]}}


def evaluate(ctx, node, inputs):
    clip, mask, tracks = inputs["image"], inputs.get("mask"), inputs.get("tracks")
    _require_original(clip)
    directory, mask_stamps = _selected_masks(clip, mask)
    if tracks is not None:
        _require_same_shot(clip, tracks.clip)
    static = tuple(track for track in tracks.tracks if track.static) if tracks is not None else ()
    preview = node.params["profile"] == "preview"
    options = {"camera_model": node.params["camera_model"], "focal_px": node.params["focal"] or None,
               "feature_max_size": node.params["feature_size"] or None, "use_gpu": node.params["gpu"],
               "preview_quality": node.params["quality"] if preview else DEFAULT_QUALITY, "preview": preview}
    custom_tracking = {}
    if node.params["advanced"]:
        custom_tracking = {item.key: node.params[item.key] for item in _ADVANCED_OPTIONS if node.params[item.key]}
    media = _footage_stamp(clip)
    track_records = [track.record() for track in static]

    def solve_key(settings, *revision):
        if custom_tracking:
            settings = {**settings, "tracking_overrides": custom_tracking}
        return _stamp(_CACHE_VERSION, "solve", *revision, media, settings, mask_stamps, track_records)

    signature = solve_key(options) if preview else solve_key(options, _FULL_SOLVE_REVISION)
    aliases = () if preview else (solve_key(options, 1), solve_key(options))
    # Older full solves included an unused preview quality in their cache key.
    if not preview and not custom_tracking:
        aliases += tuple(solve_key({**options, "preview_quality": quality})
                         for quality in PREVIEW_LEVELS if quality != DEFAULT_QUALITY)
    valid_signatures = {signature, *aliases}

    def compute(cache):
        started = monotonic()
        previous = _previous_solution(cache, aliases, clip.project)
        solution = previous
        changed = previous is None
        if previous is None or not _complete(previous):
            tool = find_colmap()
            if tool is None:
                raise RuntimeError(Message("COLMAP не найден. Запустите Setup.ps1 из папки приложения."))
            overrides = TrackingOverrides(**custom_tracking) if custom_tracking else None
            solution = None if previous is None else _recover_previous(
                ctx, clip, cache, previous, tool=tool, use_gpu=options["use_gpu"],
                overrides=overrides, masks_dir=directory,
            )
            if solution is None:
                advanced = {"tracking_overrides": overrides} if overrides is not None else {}
                solution = solve_shot(clip.project.frames_dir, cache / "camera", clip.project.tracking_frames(),
                                      colmap=tool, masks_dir=directory, progress=ctx.progress, cancel=ctx.cancel,
                                      live=ctx.progress if ctx.live else None, **options, **advanced)
            changed = solution is not previous
        solution = clip.project._solution_timeline({**solution, "tracking_range": list(clip.project.tracking_range)})
        if previous is not None and not solution.get("pose_stabilization"):
            masks_path = ctx.project._model_paths(solution, relative=False).get("effective_masks_dir")
            stabilized = stabilize_recovered_camera(solution, clip.project.frames_dir, masks_path or directory,
                                                    progress=ctx.progress, cancel=ctx.cancel)
            changed = changed or stabilized is not solution
            solution = stabilized
        if static and changed:
            solution = refine_camera_with_tracks(solution, static, progress=ctx.progress, cancel=ctx.cancel)
        if media != _footage_stamp(clip) or mask_stamps != _selected_masks(clip, mask)[1]:
            raise RuntimeError(Message("Входные файлы изменились во время расчёта камеры."))
        if previous is not None and changed:
            solution["summary"] = {**solution["summary"], "elapsed_seconds": monotonic() - started}
        token = solution.get("solve_token") if not changed else None
        solution.update(footage={k: clip.project.data.get(k) for k in _SHOT_METADATA},
                        graph_signature=signature, solve_token=token or uuid4().hex)
        return ctx.project._model_paths(solution, relative=True)

    def current(value):
        key = value.get("graph_signature")
        if key not in valid_signatures or not value.get("frames"):
            return False
        if key == signature or not ctx.execute:
            return True
        return _complete(value) and (not value.get("summary", {}).get("recovered_frames")
                                     or bool(value.get("pose_stabilization")))

    value = _cache(ctx, node, signature, SPEC.title, compute, aliases=aliases, valid=current)
    solution = fill_camera_gaps(ctx.project._model_paths(value, relative=False), node.params["interpolate_gap"])
    return Camera(clip, solution)


SPEC = NodeSpec("Рассчитать камеру", "camera", (IMAGE, optional(MASK), optional(TRACKS)), (CAMERA,), (
    choice("profile", "full", "Режим расчёта камеры", PROFILES),
    choice("camera_model", "SIMPLE_RADIAL", "Модель объектива", tuple((model, model) for model in CAMERA_MODELS)),
    number("focal", 0., 0., 100000., "Фокусное расстояние", " px"),
    choice("feature_size", 0, "Размер поиска SIFT", (("Исходный размер", 0), ("1280 px", 1280), ("1920 px", 1920))),
    choice("quality", DEFAULT_QUALITY, "Скорость и детализация расчёта",
           tuple((quality.name, key) for key, quality in PREVIEW_LEVELS.items()), visible_when=("profile", "preview")),
    boolean("gpu", True, "Использовать GPU"),
    number("interpolate_gap", DEFAULT_MAX_POSE_GAP, 0, MAX_POSE_GAP, "Макс. пропуск для интерполяции",
           special_value_text="Интерполяция отключена"),
    boolean("advanced", False, "Расширенные настройки трекинга"),
    *_ADVANCED_OPTIONS,
), "Трекинг")
NODE = NodeType("solve_camera", SPEC, evaluate, order=80, auto_preview=True)
