"""Non-destructive editing and rendering of cached 16-bit object mattes."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from .i18n import Message
from .project import check_cancel, write_json


UNMARKED, BACKGROUND, UNKNOWN, FOREGROUND = 64, 0, 128, 255
BRUSH_LABELS = {"foreground": FOREGROUND, "background": BACKGROUND, "unknown": UNKNOWN}


def _is_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{32}", value) is not None


@dataclass(frozen=True)
class AlphaSettings:
    shift: float = 0.
    feather: float = 0.
    black: float = 0.
    white: float = 1.
    chatter: float = 0.
    holdout: str | None = None

    def __post_init__(self):
        if not (-64 <= self.shift <= 64 and 0 <= self.feather <= 64
                and 0 <= self.black < self.white <= 1 and 0 <= self.chatter <= 1):
            raise ValueError(Message("Настройки альфы выходят за допустимый диапазон."))
        if self.holdout is not None and not _is_id(self.holdout):
            raise ValueError(Message("Некорректный идентификатор исключающего объекта."))


@dataclass(frozen=True)
class BrushStroke:
    kind: str
    radius: int
    points: tuple[tuple[float, float], ...]

    def __post_init__(self):
        if self.kind not in BRUSH_LABELS or not 1 <= self.radius <= 256 or not self.points:
            raise ValueError(Message("Некорректная кисть уточнения края."))
        if any(not (0 <= x < 2**24 and 0 <= y < 2**24) for x, y in self.points):
            raise ValueError(Message("Некорректные координаты кисти уточнения края."))


@dataclass(frozen=True)
class RefinedPatch:
    id: str
    take_id: str

    def __post_init__(self):
        if not (_is_id(self.id) and _is_id(self.take_id)):
            raise ValueError(Message("Некорректный идентификатор правки края."))


@dataclass(frozen=True)
class ObjectEdits:
    global_settings: AlphaSettings = AlphaSettings()
    frame_settings: dict[int, AlphaSettings] = field(default_factory=dict)
    strokes: dict[int, tuple[BrushStroke, ...]] = field(default_factory=dict)
    patches: dict[int, RefinedPatch] = field(default_factory=dict)

    def settings(self, index):
        return self.frame_settings.get(index, self.global_settings)

    def with_settings(self, settings, index=None):
        if index is None:
            return replace(self, global_settings=settings)
        return replace(self, frame_settings={**self.frame_settings, index: settings})

    def reset_settings(self, index=None):
        if index is None:
            return replace(self, global_settings=AlphaSettings())
        return replace(self, frame_settings={k: v for k, v in self.frame_settings.items() if k != index})

    def with_stroke(self, index, stroke):
        return replace(self, strokes={**self.strokes, index: (*self.strokes.get(index, ()), stroke)},
                       patches={k: v for k, v in self.patches.items() if k != index})

    def clear_strokes(self, index):
        return replace(self, strokes={k: v for k, v in self.strokes.items() if k != index},
                       patches={k: v for k, v in self.patches.items() if k != index})


def load_edits(root):
    path = root / "adjustments.json"
    if not path.is_file():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["version"] != 1:
            raise ValueError(Message("Неизвестная версия правок матте."))
        edits = {}
        for ident, entry in document["objects"].items():
            if not _is_id(ident):
                raise ValueError(Message("Некорректный идентификатор объекта матте."))
            settings = {int(i): AlphaSettings(**item) for i, item in entry.get("frame_settings", {}).items()}
            strokes = {
                int(i): tuple(BrushStroke(item["kind"], item["radius"], tuple(tuple(xy) for xy in item["points"]))
                              for item in row)
                for i, row in entry.get("strokes", {}).items()
            }
            patches = {int(i): RefinedPatch(**item) for i, item in entry.get("patches", {}).items()}
            if any(i < 0 for i in (*settings, *strokes, *patches)):
                raise ValueError(Message("Номер кадра матте меньше нуля."))
            edits[ident] = ObjectEdits(AlphaSettings(**entry.get("global_settings", {})), settings, strokes, patches)
        return edits
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(Message("Не удалось прочитать правки матте. {0}", error)) from error


def save_edits(root, edits):
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "adjustments.json", {
        "version": 1,
        "objects": {ident: asdict(edit) for ident, edit in edits.items() if edit != ObjectEdits()},
    }, pretty=True)


def read_alpha(path):
    alpha = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if alpha is None or alpha.dtype != np.uint16 or alpha.ndim != 2:
        raise RuntimeError(Message("Повреждено матте в файле «{0}».", path.name))
    return alpha


def write_alpha(path, alpha):
    ok, payload = cv2.imencode(".png", alpha, (cv2.IMWRITE_PNG_COMPRESSION, 3))
    if not ok:
        raise RuntimeError(Message("Не удалось записать матте в файл «{0}».", path.name))
    payload.tofile(path)


def brush_labels(shape, strokes, source_shape=None):
    height, width = shape
    native_height, native_width = source_shape or shape
    sx, sy = width / native_width, height / native_height
    labels = np.full(shape, UNMARKED, dtype=np.uint8)
    for stroke in strokes:
        label = BRUSH_LABELS[stroke.kind]
        radius = max(1, round(stroke.radius * min(sx, sy)))
        points = [(round((x + .5) * sx - .5), round((y + .5) * sy - .5)) for x, y in stroke.points]
        for a, b in zip(points, points[1:]):
            cv2.line(labels, a, b, label, 2 * radius, cv2.LINE_8)
        cv2.circle(labels, points[0], radius, label, cv2.FILLED)
        if len(points) > 1:
            cv2.circle(labels, points[-1], radius, label, cv2.FILLED)
    return labels


def _preview_size(shape, max_side):
    height, width = shape
    if max_side is None or max(height, width) <= max_side:
        return width, height
    ratio = max_side / max(height, width)
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def _radius_filter(alpha, radius, operation):
    if radius == 0:
        return alpha
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return operation(alpha, kernel)


def _tune_alpha(alpha, settings, scale):
    radius = abs(settings.shift) * scale
    if radius:
        operator = cv2.dilate if settings.shift > 0 else cv2.erode
        lower = int(radius)
        lower_alpha = _radius_filter(alpha, lower, operator)
        mix = radius - lower
        if mix:
            upper_alpha = _radius_filter(alpha, lower + 1, operator)
            alpha = cv2.addWeighted(lower_alpha, 1 - mix, upper_alpha, mix, 0)
        else:
            alpha = lower_alpha
    if settings.feather:
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(.01, settings.feather * scale * .5),
                                 borderType=cv2.BORDER_REPLICATE)
    if settings.black > 0 or settings.white < 1:
        alpha = np.clip((alpha - settings.black) / (settings.white - settings.black), 0, 1)
    return alpha


class MatteProcessor:
    """Apply one set of source-space edits for preview and for both exports."""

    def __init__(self, root, frame_paths, objects, edits):
        self.root = root
        self.frame_paths = frame_paths if isinstance(frame_paths, Mapping) else dict(enumerate(frame_paths))
        self.objects = objects if isinstance(objects, Mapping) else {obj.id: obj for obj in objects}
        self.edits = edits
        self._cache = OrderedDict()
        self._flow_cache = OrderedDict()

    def has_edits(self, obj, index):
        edit = self.edits.get(obj.id)
        return bool(edit and (edit.settings(index) != AlphaSettings() or edit.strokes.get(index)
                              or self._patch(obj, edit, index)))

    def _patch(self, obj, edit, index):
        patch = edit.patches.get(index)
        return matte_patch_path(self.root, obj, patch) if patch else None

    def _cached(self, key, read):
        if key not in self._cache:
            self._cache[key] = read()
            if len(self._cache) > 8:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return self._cache[key]

    def _gray(self, frame_index, size):
        def read():
            path = Path(self.frame_paths[frame_index])
            raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise RuntimeError(Message("Не удалось прочитать кадр «{0}».", path.name))
            return cv2.resize(raw, size, interpolation=cv2.INTER_AREA)

        return self._cached(("gray", frame_index, size), read)

    def _alpha(self, path):
        return self._cached(("alpha", path), lambda: read_alpha(path))

    def _motion(self, current_index, nearby_index, size):
        key = (current_index, nearby_index, size)
        if key in self._flow_cache:
            self._flow_cache.move_to_end(key)
            return self._flow_cache[key]
        a = self._gray(current_index, size)
        b = self._gray(nearby_index, size)
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        flow.setFinestScale(0)
        forward, backward = flow.calc(a, b, None), flow.calc(b, a, None)
        result = _motion_map(a, b, forward, backward)
        self._flow_cache[(nearby_index, current_index, size)] = _motion_map(b, a, backward, forward)
        self._flow_cache[key] = result
        while len(self._flow_cache) > 6:
            self._flow_cache.popitem(last=False)
        return result

    def _reduce_chatter(self, alpha, obj, index, strength):
        from .matte import matte_path

        if (not obj.take.first < index < obj.take.last
                or not all(i in self.frame_paths for i in (index - 1, index, index + 1))):
            return alpha
        size = _preview_size(alpha.shape, 640)
        if min(size) < 16:
            return alpha
        center = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
        neighbors, confidence = [], []
        for nearby in (index - 1, index + 1):
            path = matte_path(self.root, obj, nearby)
            if not path.is_file():
                return alpha
            try:
                x, y, reliable = self._motion(index, nearby, size)
            except cv2.error:
                return alpha
            nearby_alpha = cv2.resize(self._alpha(path), size, interpolation=cv2.INTER_AREA)
            warped = cv2.remap(nearby_alpha, x, y, cv2.INTER_LINEAR)
            neighbors.append(warped.astype(np.float32) / 65535)
            confidence.append(reliable)
        before, after = neighbors
        edge = cv2.morphologyEx((center >= .5).astype(np.uint8), cv2.MORPH_GRADIENT,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        agree = (np.abs(before - after) <= .24) & confidence[0] & confidence[1] & (edge > 0)
        if not agree.any():
            return alpha
        median = np.clip(center, np.minimum(before, after), np.maximum(before, after))
        delta = np.where(agree, (median - center) * strength, 0.).astype(np.float32)
        corrected = cv2.resize(delta, alpha.shape[::-1], interpolation=cv2.INTER_LINEAR)
        valid = cv2.resize(agree.astype(np.uint8), alpha.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        corrected[~valid] = 0
        return np.clip(alpha + corrected, 0, 1)

    def render(self, obj, index, *, max_side=None, original=False):
        from .matte import matte_path

        base = self._alpha(matte_path(self.root, obj, index))
        size = _preview_size(base.shape, max_side)
        pixels = base if size == base.shape[::-1] else cv2.resize(base, size, interpolation=cv2.INTER_AREA)
        if original or not self.has_edits(obj, index):
            return pixels
        edit = self.edits[obj.id]
        settings = edit.settings(index)
        alpha = pixels.astype(np.float32) / 65535
        patch = self._patch(obj, edit, index)
        if settings.chatter:
            alpha = self._reduce_chatter(alpha, obj, index, settings.chatter)
        strokes = edit.strokes.get(index, ())
        labels = brush_labels(alpha.shape, strokes, base.shape) if strokes else None
        if patch and labels is not None:
            refined = self._alpha(patch)
            if refined.shape != base.shape:
                raise RuntimeError(Message("Правка матте имеет неверное разрешение."))
            if size != refined.shape[::-1]:
                refined = cv2.resize(refined, size, interpolation=cv2.INTER_AREA)
            alpha[labels == UNKNOWN] = refined[labels == UNKNOWN].astype(np.float32) / 65535
        alpha = _tune_alpha(alpha, settings, min(size[0] / base.shape[1], size[1] / base.shape[0]))
        if labels is not None:
            alpha[labels == FOREGROUND] = 1.
            alpha[labels == BACKGROUND] = 0.
        holdout = self.objects.get(settings.holdout)
        if holdout and holdout.id != obj.id and holdout.take and holdout.take.first <= index <= holdout.take.last:
            source = matte_path(self.root, holdout, index)
            if source.is_file():
                excluded = self._alpha(source)
                if excluded.shape != base.shape:
                    raise RuntimeError(Message("Маска исключения имеет неверное разрешение."))
                if size != excluded.shape[::-1]:
                    excluded = cv2.resize(excluded, size, interpolation=cv2.INTER_AREA)
                alpha *= 1. - excluded.astype(np.float32) / 65535
        return np.rint(np.clip(alpha, 0, 1) * 65535).astype(np.uint16)


def _motion_map(current, nearby, forward, backward):
    height, width = current.shape
    y, x = np.indices(current.shape, dtype=np.float32)
    map_x, map_y = x + forward[..., 0], y + forward[..., 1]
    reverse = cv2.remap(backward, map_x, map_y, cv2.INTER_LINEAR)
    error = np.linalg.norm(forward + reverse, axis=2)
    warped = cv2.remap(nearby, map_x, map_y, cv2.INTER_LINEAR)
    kernel = np.ones((5, 5), np.uint8)
    texture = cv2.dilate(current, kernel) - cv2.erode(current, kernel)
    reliable = ((map_x >= 0) & (map_x < width - 1) & (map_y >= 0) & (map_y < height - 1)
                & (error <= 1.25) & (cv2.absdiff(current, warped) <= 18) & (texture >= 5))
    return map_x, map_y, reliable


def _patch_path(root, ident, patch):
    return root / ident / "trimap-patches" / f"{patch}.png"


def matte_patch_path(root, obj, patch):
    if obj.take is None:
        return None
    if patch.take_id == obj.take.id:
        path = _patch_path(root, obj.id, patch.id)
    else:
        path = root / obj.id / obj.take.id / "refined-patches" / f"{patch.id}.png"
    return path if path.is_file() else None


def run_trimap_refine(root, obj, index, plate_path, object_edits, python, *, progress=None, cancel=None):
    from .matte import matte_path
    from .splats import _run_process

    check_cancel(cancel)
    if not obj.take or not obj.take.first <= index <= obj.take.last:
        raise ValueError(Message("Сначала рассчитайте матте для этого кадра."))
    strokes = object_edits.strokes.get(index, ())
    if not any(stroke.kind == "unknown" for stroke in strokes):
        raise ValueError(Message("Отметьте кистью область уточнения на краю объекта."))
    root.mkdir(parents=True, exist_ok=True)
    patch = RefinedPatch(uuid4().hex, obj.take.id)
    destination = _patch_path(root, obj.id, patch.id)
    with TemporaryDirectory(prefix=".trimap-", dir=root) as temporary:
        work = Path(temporary)
        manifest = work / "trimap.json"
        output = work / "alpha.png"
        write_json(manifest, {
            "plate": str(Path(plate_path).resolve()),
            "alpha": str(matte_path(root, obj, index).resolve()),
            "output": str(output.resolve()),
            "strokes": [asdict(stroke) for stroke in strokes],
        })
        if progress:
            progress(Message("Уточнение края матте по RGB…"))
        worker = Path(__file__).with_name("matte_trim_worker.py")
        _run_process([str(python), "-X", "utf8", str(worker), str(manifest)], work, work / "trimap.log",
                     cancel, progress)
        check_cancel(cancel)
        if not output.is_file():
            raise RuntimeError(Message("Уточнение края не записало матте."))
        destination.parent.mkdir(parents=True, exist_ok=True)
        output.rename(destination)
    return replace(object_edits, patches={**object_edits.patches, index: patch})
