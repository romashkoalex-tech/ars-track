"""Evaluate the compositing graph on a frame and render its sequence outputs."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import ClassVar
from uuid import uuid4

import cv2
import numpy as np

from .depth import MODEL, DepthScale, _depth_samples, _infer, _relative_scale, _scene_scale
from .exporter import Lens, _lens
from .i18n import Message
from .matte import ObjectMatte, load_mattes, matte_path, matte_root
from .matte_edit import AlphaSettings, MatteProcessor, _preview_size, _tune_alpha, load_edits, write_alpha
from .node_graph import Graph, Node, SPECS
from .project import ShotProject, check_cancel, report, write_json


@dataclass(frozen=True)
class PlateValue:
    kind: ClassVar[str] = "image"
    pixels: np.ndarray  # RGB uint8


@dataclass(frozen=True)
class MatteValue:
    kind: ClassVar[str] = "matte"
    pixels: np.ndarray  # Float32 alpha in [0, 1]
    note: Message | None = None


@dataclass(frozen=True)
class DepthValue:
    kind: ClassVar[str] = "depth"
    pixels: np.ndarray  # Float32 camera-axis Z, zero outside coverage
    coverage: np.ndarray
    units: str
    limits: tuple[float, float]

    def display(self) -> np.ndarray:
        near, far = self.limits
        inverse = np.divide(1., self.pixels, out=np.zeros_like(self.pixels), where=self.coverage)
        normalized = np.clip((inverse - 1. / far) / (1. / near - 1. / far), 0, 1)
        return np.where(self.coverage, np.rint(normalized * 255), 0).astype(np.uint8)


@dataclass(frozen=True)
class DepthStatus:
    units: str
    limits: tuple[float, float]
    first: int
    last: int


@dataclass(frozen=True)
class _DepthData:
    status: DepthStatus
    scale: DepthScale
    fields: np.ndarray


@dataclass(frozen=True)
class _ObjectAlpha:
    obj: ObjectMatte
    use_project_edits: bool = False
    settings: tuple[AlphaSettings, ...] = ()


_PLATE_SOURCE = object()
_CACHE_VERSION = 1


def _cache(cache, key, build, limit):
    if key not in cache:
        cache[key] = build()
        if len(cache) > limit:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    return cache[key]


def _smoothstep(values):
    clipped = np.clip(values, 0., 1.)
    return clipped * clipped * (3. - 2. * clipped)


def _range_alpha(depth, params):
    if params["auto"]:
        alpha = np.ones_like(depth.pixels)
    else:
        near, far, softness = params["near"], params["far"], params["softness"]
        z = depth.pixels
        if softness:
            softness = max(softness, np.finfo(np.float32).tiny)
            front = 1. + np.clip(z - near, -softness, 0.) / softness
            back = 1. + np.clip(far - z, -softness, 0.) / softness
            alpha = _smoothstep(front) * _smoothstep(back)
        else:
            alpha = ((near <= z) & (z <= far)).astype(np.float32)
    if params["invert"]:
        alpha = 1. - alpha
    alpha[~depth.coverage] = 0.
    return MatteValue(alpha)


class NodeRenderer:
    """Keep source and optics state for one project snapshot on one worker."""

    def __init__(self, project: ShotProject, solution=None, *, meter_scale=None, objects=None, edits=None):
        self.project = copy(project)
        self.project.data = project.data.copy()
        self.size = project.image_size
        self.bounds = project.tracking_range
        self._meter_scale = meter_scale
        solution = solution or {}
        solved_first = solution.get("tracking_range", (0, 0))[0]
        self._solved = {}
        for i, frame in enumerate(solution.get("frames", ())):
            index = frame.get("plate_index", solved_first + i)
            if 0 <= index < len(project.frames) and frame.get("file_name") == project.frames[index]["file_name"]:
                self._solved[index] = frame
        self._cameras = {str(key): camera for key, camera in solution.get("cameras", {}).items()}
        self._points = solution.get("points", ())
        self._single_camera = next(iter(self._cameras)) if len(self._cameras) == 1 else None
        self._lenses: dict[str, Lens] = {}
        self._plates: OrderedDict = OrderedDict()
        self._maps: OrderedDict = OrderedDict()
        self._depth_values: OrderedDict = OrderedDict()
        self._matte_root = matte_root(project)
        objects = list(load_mattes(project) if objects is None else objects)
        self._matte_processor = MatteProcessor(self._matte_root,
                                               {i: project.frame_path(i) for i in range(len(project.frames))},
                                               objects, load_edits(self._matte_root) if edits is None else dict(edits))
        self._default_object = next((obj for obj in objects if obj.matches(*self.bounds)), objects[0] if objects else None)
        self._valid_takes = {obj.id for obj in objects if obj.take and obj.matches(obj.take.first, obj.take.last)}
        self._cache_root = project.subdir("work") / "node-depth"
        self._cache_pointer = self._cache_root / f"{self.bounds[0]:06d}-{self.bounds[1]:06d}.json"
        self._depth_data: _DepthData | None = None

    def _camera(self, index):
        name = str(self._solved.get(index, {}).get("camera_id"))
        return name if name in self._cameras else self._single_camera

    def space(self, index: int) -> str:
        return "undistorted" if self._camera(index) is not None else "original"

    def _lens_at(self, index):
        name = self._camera(index)
        if name is None:
            return None
        if name not in self._lenses:
            lens = _lens(self._cameras[name])
            if (lens.width, lens.height) != self.size:
                raise ValueError(Message("Для экспорта все кадры должны иметь одинаковое разрешение."))
            self._lenses[name] = lens
        return self._lenses[name]

    def _project(self, pixels, size, lens, interpolation):
        source_size = pixels.shape[1], pixels.shape[0]
        if lens is None or not lens.needs_remap:
            return pixels if source_size == size else cv2.resize(pixels, size, interpolation=interpolation), None

        def mapping():
            x, y = _cache(self._maps, (id(lens), size), resized_map, 3)
            valid = (x >= -.5) & (x < lens.width - .5) & (y >= -.5) & (y < lens.height - .5)
            if source_size != self.size:
                x = (x + .5) * (source_size[0] / lens.width) - .5
                y = (y + .5) * (source_size[1] / lens.height) - .5
            return x, y, valid

        def resized_map():
            x, y = lens.undistort_map()
            if size != self.size:
                x = cv2.resize(x, size, interpolation=cv2.INTER_LINEAR)
                y = cv2.resize(y, size, interpolation=cv2.INTER_LINEAR)
            return x, y

        x, y, valid = _cache(self._maps, (id(lens), size, source_size), mapping, 3)
        return cv2.remap(pixels, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), valid

    def _plate(self, index, size, lens):
        def read():
            path = self.project.frame_path(index)
            raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is None or raw.shape[1::-1] != self.size:
                raise RuntimeError(Message("Не удалось прочитать кадр «{0}».", path.name))
            if size != self.size:
                raw = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
            bgr, valid = self._project(raw, size, lens, cv2.INTER_AREA)
            if valid is not None:
                bgr[~valid] = 0
            return PlateValue(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        if size == self.size and max(size) > 1280:
            return read()
        return _cache(self._plates, (index, size), read, 5)

    def matte_object(self, node: Node) -> ObjectMatte | None:
        ident = node.params["object_id"]
        return self._matte_processor.objects.get(ident) if ident else self._default_object

    def _matte(self, recipe, index, size, lens):
        obj = recipe.obj
        if obj.id not in self._valid_takes or not obj.take.first <= index <= obj.take.last:
            raise ValueError(Message("Матте объекта «{0}» не рассчитано для кадра {1}.", obj.name, index + 1))
        path = matte_path(self._matte_root, obj, index)
        if self._matte_processor._alpha(path).shape[::-1] != self.size:
            raise ValueError(Message("Повреждено матте объекта «{0}» на кадре {1}.", obj.name, index + 1))
        stored = self._matte_processor.render(obj, index, max_side=max(size), original=not recipe.use_project_edits)
        alpha = stored.astype(np.float32) / 65535.
        scale = min(size[0] / self.size[0], size[1] / self.size[1])
        for settings in recipe.settings:
            alpha = _tune_alpha(alpha, settings, scale)
        alpha, valid = self._project(alpha, size, lens, cv2.INTER_AREA)
        if valid is not None:
            alpha[~valid] = 0.
        return MatteValue(alpha)

    def depth_cached(self) -> bool:
        """Cheap filesystem hint. depth_status() validates the payload and fits its scale."""
        return self._cache_pointer.is_file()

    def _input_signature(self):
        first, last = self.bounds
        files = []
        for index in range(first, last + 1):
            path = self.project.frame_path(index)
            stat = path.stat()
            files.append((path.name, stat.st_size, stat.st_mtime_ns))
        inputs = self.bounds, self.size, self.project.fps, MODEL, files
        return sha256(json.dumps(inputs, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _calibrate_depth(self, fields):
        first, last = self.bounds
        frames = [self._solved.get(i, self.project.frames[i]) for i in range(first, last + 1)]
        sample = _depth_samples(fields)
        scale = (_scene_scale(fields, frames, self._points, self.size, self._meter_scale is not None,
                              self._meter_scale or 1.) or _relative_scale(sample))
        low, high = np.percentile(sample, (2, 98))
        near, far = map(float, scale.linear_depth(np.array([high, low])))
        if far - near < max(1e-6, near * 1e-6):
            near, far = scale.near, scale.far
        return _DepthData(DepthStatus(scale.units, (near, far), first, last), scale, fields)

    def _load_depth(self):
        if self._depth_data is None and self.depth_cached():
            try:
                index = json.loads(self._cache_pointer.read_text(encoding="utf-8"))
                token = index["data_id"]
                if (index["version"] != _CACHE_VERSION or re.fullmatch(r"[0-9a-f]{32}", token) is None
                        or index["inputs"] != self._input_signature()):
                    return None
                fields = np.load(self._cache_root / f"{token}.npy", mmap_mode="r", allow_pickle=False)
                if (fields.dtype != np.float32 or fields.ndim != 3 or min(fields.shape) < 1
                        or len(fields) != self.bounds[1] - self.bounds[0] + 1 or not _depth_samples(fields).size):
                    return None
                self._depth_data = self._calibrate_depth(fields)
            except (OSError, KeyError, TypeError, ValueError):
                return None
        return self._depth_data

    def depth_status(self) -> DepthStatus | None:
        depth = self._load_depth()
        return depth.status if depth is not None else None

    def build_depth(self, progress=None, cancel=None) -> DepthStatus:
        check_cancel(cancel)
        if not self.project.frames:
            raise ValueError(Message("Сначала импортируйте видео."))
        cached = self.depth_status()
        if cached is not None:
            return cached
        self._cache_root.mkdir(parents=True, exist_ok=True)
        inputs = self._input_signature()
        with TemporaryDirectory(prefix=".calculate-", dir=self._cache_root) as temporary:
            work = Path(temporary) / "inference"
            fields, details = _infer(work, self.project.frames_dir, self.project.tracking_frames(), self.size,
                                     self.project.fps, progress, cancel)
            depth = self._calibrate_depth(fields)
            check_cancel(cancel)
            if self._input_signature() != inputs:
                raise RuntimeError(Message("Кадры шота изменились во время расчёта глубины."))
            token = uuid4().hex
            data_path = self._cache_root / f"{token}.npy"
            # The model writes a complete NPY under the temporary inference directory.
            staged = work / "disparities.npy"
            check_cancel(cancel)
            staged.rename(data_path)
            try:
                check_cancel(cancel)
                write_json(self._cache_pointer, {"version": _CACHE_VERSION, "data_id": token, "inputs": inputs,
                                                 "engine": MODEL, "inference": details}, pretty=True)
            except BaseException:
                data_path.unlink(missing_ok=True)
                raise
        self._depth_data = replace(depth, fields=np.load(data_path, mmap_mode="r", allow_pickle=False))
        return depth.status

    def _depth(self, index, size, lens):
        data = self._load_depth()
        if data is None:
            raise ValueError(Message("Сначала рассчитайте глубину для диапазона шота в ноде «Карта глубины»."))
        low, high = data.status.first, data.status.last
        if not low <= index <= high:
            raise ValueError(Message("На кадре {0} нет глубины. Рассчитанный диапазон · {1}–{2}.", index + 1, low + 1, high + 1))

        def read():
            disparity, valid = self._project(data.fields[index - low], size, lens, cv2.INTER_LINEAR)
            finite = np.isfinite(disparity)
            valid = finite if valid is None else valid & finite
            z = np.where(valid, data.scale.linear_depth(disparity), 0.).astype(np.float32, copy=False)
            return DepthValue(z, valid, data.status.units, data.status.limits)

        if max(size) > 1280:
            return read()
        return _cache(self._depth_values, (index, size), read, 3)

    def frame(self, graph: Graph, index: int, *, max_side=None, cancel=None) -> _FrameEvaluation:
        if not 0 <= index < len(self.project.frames):
            raise ValueError(Message("Кадр {0} находится за границами шота.", index + 1))
        return _FrameEvaluation(self, graph, index, max_side, cancel)

    def render(self, index, node_id, *, graph, max_side=None, cancel=None):
        return self.frame(graph, index, max_side=max_side, cancel=cancel).render(node_id)

    def export_png(self, graph, node_id, bounds, destination, *, progress=None, cancel=None) -> Path:
        check_cancel(cancel)
        if graph.node(node_id).kind != "png":
            raise ValueError(Message("Для экспорта выберите ноду «PNG 16 бит»."))
        first, last = bounds
        if not 0 <= first <= last < len(self.project.frames):
            raise ValueError(Message("Диапазон экспорта выходит за границы шота."))
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError(Message("Папка экспорта уже существует · {0}", destination))
        destination.parent.mkdir(parents=True, exist_ok=True)
        original = []
        depth_used = False
        count = last - first + 1
        with TemporaryDirectory(prefix=".node-export-", dir=destination.parent) as temporary:
            stage = Path(temporary) / "files"
            stage.mkdir()
            for row, index in enumerate(range(first, last + 1), 1):
                check_cancel(cancel)
                frame = self.frame(graph, index, cancel=cancel)
                alpha = frame.render(node_id).pixels
                png = np.rint(np.clip(alpha, 0., 1.) * 65535.).astype(np.uint16)
                write_alpha(stage / f"{index:06d}.png", png)
                if frame.space == "original":
                    original.append(index)
                depth_used |= frame.depth_used
                if row == 1 or row == count or row % 10 == 0:
                    report(progress, Message("Запись PNG 16 бит · {0} / {1}", row, count))
            space = "original" if len(original) == count else "mixed" if original else "undistorted"
            metadata = {"version": 1, "node_id": node_id, "graph": graph.as_dict(), "fps": self.project.fps,
                        "resolution": list(self.size), "space": space, "plate_range": [first, last],
                        "sequence": "{plate_index:06d}.png",
                        "format": "PNG uint16 grayscale; 0 = background; 65535 = foreground"}
            if original and space == "mixed":
                metadata["original_plate_indices"] = original
            if depth_used:
                depth = self._depth_data
                metadata["depth"] = {"engine": MODEL, "units": depth.status.units, "scene_fit": depth.scale.fit}
            write_json(stage / "matte.json", metadata, pretty=True)
            check_cancel(cancel)
            if destination.exists():
                raise FileExistsError(Message("Папка экспорта уже существует · {0}", destination))
            stage.rename(destination)
        return destination


class _FrameEvaluation:
    def __init__(self, renderer, graph, index, max_side, cancel):
        self.renderer, self.graph, self.index, self.cancel = renderer, graph, index, cancel
        self.space = renderer.space(index)
        self.depth_used = False
        self._size = _preview_size(renderer.size[::-1], max_side)
        self._pixel_scale = min(self._size[0] / renderer.size[0], self._size[1] / renderer.size[1])
        self._lens = renderer._lens_at(index)
        self._values = {}
        self._mattes = {}

    def plate(self) -> PlateValue:
        check_cancel(self.cancel)
        return self.renderer._plate(self.index, self._size, self._lens)

    def render(self, node_id: str) -> PlateValue | MatteValue | DepthValue:
        return self._materialize(self._evaluate(node_id))

    def input(self, node_id: str, port_key: str) -> PlateValue | MatteValue | DepthValue:
        return self._materialize(self._evaluate(self._source(self.graph.node(node_id), port_key)))

    def _source(self, node, port_key):
        link = self.graph.source(node.id, port_key)
        if link is None:
            spec = SPECS[node.kind]
            port = next(port for port in spec.inputs if port.key == port_key)
            raise ValueError(Message("У ноды «{0}» не подключён вход «{1}».", Message(spec.title), Message(port.label)))
        return link.source

    def _materialize(self, value):
        check_cancel(self.cancel)
        if value is _PLATE_SOURCE:
            return self.plate()
        if isinstance(value, _ObjectAlpha):
            key = value.obj.id, value.use_project_edits, value.settings
            if key not in self._mattes:
                self._mattes[key] = self.renderer._matte(value, self.index, self._size, self._lens)
            return self._mattes[key]
        return value

    def _evaluate(self, node_id):
        # Resolve only ancestors of the requested output. Iteration also supports deep graphs.
        todo = [(node_id, None)]
        while todo:
            check_cancel(self.cancel)
            ident, dependencies = todo.pop()
            if ident in self._values:
                continue
            node = self.graph.node(ident)
            if dependencies is None:
                keys = tuple(self._source(node, port.key) for port in SPECS[node.kind].inputs if not port.optional)
                todo.append((ident, keys))
                todo.extend((key, None) for key in reversed(keys) if key not in self._values)
            else:
                self._values[ident] = self._apply(node, tuple(self._values[key] for key in dependencies))
        return self._values[node_id]

    def _apply(self, node, inputs):
        match node.kind:
            case "footage":
                return _PLATE_SOURCE
            case "matte":
                obj = self.renderer.matte_object(node)
                if obj is None:
                    raise ValueError(Message("Выберите объект для матте в параметрах ноды."))
                return _ObjectAlpha(obj)
            case "refine":
                return self._refine(inputs[0], node.params)
            case "depth":
                self.depth_used = True
                return self.renderer._depth(self.index, self._size, self._lens)
            case "z_range":
                return _range_alpha(inputs[0], node.params)
            case "combine_mattes":
                from .nodes.combine_mattes import OPERATIONS

                left, right = (self._materialize(value).pixels for value in inputs)
                return MatteValue(OPERATIONS[node.params["operation"]](left, right))
            case "png":
                return inputs[0]
        raise ValueError(Message("Неизвестный тип ноды «{0}».", node.kind))

    def _refine(self, alpha, params):
        settings = AlphaSettings(shift=params["shift"], feather=params["feather"])
        if isinstance(alpha, _ObjectAlpha):
            # Existing paint and trimap edits belong to the original plate. Apply them
            # once before evaluating the graph's contour operations in connection order.
            return replace(alpha, use_project_edits=alpha.use_project_edits or params["use_project_edits"],
                           settings=alpha.settings + ((settings,) if settings != AlphaSettings() else ()))
        return MatteValue(_tune_alpha(alpha.pixels, settings, self._pixel_scale))
