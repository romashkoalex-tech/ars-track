"""Create a solver exclusion mask from the connected branches and local edits."""

from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from ..graph_shot import (
    EDIT_SOURCES, _CACHE_VERSION, _cache, _file_stamp, _footage_stamp, _legacy_camera, _legacy_profile,
    _require_covered, _require_original, _require_same_shot, _stamp, edit_project, read_tracking_mask,
)
from ..graph_types import Clip, TrackingMask
from ..i18n import Message
from ..project import check_cancel, report
from ..node_api import ALPHA, CAMERA, choice, IMAGE, MASK, NodeSpec, NodeType, optional


def _exclusions(data, camera):
    points = {key: list(rows) for key, rows in data.get("excluded_observations", {}).items()}
    ignored = set(data.get("ignored_tracks", ()))
    if ignored and camera is not None:
        for frame in camera.solution["frames"]:
            rejected = [(x, y) for ident, x, y, _ in frame.get("observations", ()) if ident in ignored]
            if rejected:
                points.setdefault(frame["file_name"], []).extend(rejected)
    return points


def _write_mask(path, pixels):
    success, encoded = cv2.imencode(".png", pixels)
    if not success:
        raise RuntimeError(Message("Не удалось сохранить маску для {0}.", path.name))
    encoded.tofile(path)


def _cache_path(directory, filename):
    if not isinstance(filename, str) or Path(filename).name != filename or filename in ("", ".", ".."):
        raise ValueError(Message("Повреждён путь к результату ноды «{0}».", Message("Маска трекинга")))
    return directory / filename


def evaluate(ctx, node, inputs):
    clip, alpha = inputs["image"], inputs.get("alpha")
    camera = inputs.get("camera") or clip.camera
    if camera:
        _require_same_shot(clip, camera.clip)
    if node.params.get("source") == "project":
        project = ctx.project
        _require_same_shot(clip, Clip(project))
        profile = camera.solution.get("summary", {}).get("profile", "auto") if camera is not None else "auto"
        preview = _legacy_profile(project, profile)
        state = project.data.get("preview", {}) if preview else project.data
        if state.get("ignored_tracks") and (camera is None or state.get("solve_token") != camera.solution.get("solve_token")):
            camera = _legacy_camera(project, "preview" if preview else "full", required=False)
    else:
        project = edit_project(ctx, node, clip, camera)
        state = project.data
    manual = TrackingMask(Clip(clip.project), project.masks_dir)
    frames = clip.project.tracking_frames()
    rejected = _exclusions(state, camera)
    if alpha is None and not rejected:
        return manual
    if alpha is not None:
        _require_original(alpha.clip)
        _require_covered(clip, alpha.clip)
    version = getattr(alpha, "fingerprint", None)
    mask_stamps = [_file_stamp(path) for frame in frames
                   if (path := project.mask_path(frame["plate_index"])).is_file()]
    signature = _stamp(_CACHE_VERSION, "mask", _footage_stamp(clip), mask_stamps, rejected, version)

    def compute(cache):
        radius = max(6, round(max(project.image_size) / 240))
        names = []
        with TemporaryDirectory(prefix=".mask-", dir=cache) as temporary:
            directory = Path(temporary) / "masks"
            directory.mkdir()
            for row, frame in enumerate(frames, 1):
                check_cancel(ctx.cancel)
                index, name = frame["plate_index"], frame["file_name"]
                mask = read_tracking_mask(manual, index)
                if alpha is not None:
                    foreground = alpha.sample(index, cancel=ctx.cancel).pixels
                    if foreground.shape != mask.shape:
                        raise ValueError(Message("Размер матте не совпадает с разрешением футажа."))
                    mask[foreground >= .5] = 0
                for x, y in rejected.get(name, ()):
                    cv2.circle(mask, (math.floor(x), math.floor(y)), radius, 0, thickness=-1)
                if np.any(mask != 255):
                    names.append(name + ".png")
                    _write_mask(directory / names[-1], mask)
                if row == 1 or row == len(frames) or row % 10 == 0:
                    report(ctx.progress, Message("Маска трекинга · {0} / {1}", row, len(frames)))
            check_cancel(ctx.cancel)
            folder = "mask-" + uuid4().hex
            directory.rename(cache / folder)
        return {"folder": folder, "files": names}

    def existing(value):
        directory = _cache_path(ctx.node_dir(node.id) / "cache", value["folder"])
        return directory.is_dir() and all(_cache_path(directory, name).is_file() for name in value["files"])

    record = _cache(ctx, node, signature, SPEC.title, compute, valid=existing)
    return replace(manual, directory=ctx.node_dir(node.id) / "cache" / record["folder"])


SPEC = NodeSpec("Маска трекинга", "matte", (IMAGE, optional(ALPHA), optional(CAMERA)), (MASK,), (
    choice("source", "node", "Источник данных", EDIT_SOURCES),
), "Трекинг")
NODE = NodeType("tracking_mask", SPEC, evaluate, inline_tool="tracking_mask", order=60)
