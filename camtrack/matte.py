"""Project-local object prompts, matte rendering and PNG sequence export."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from .i18n import Message
from .local_tools import ROOT, find_pass_python, find_runtime_python
from .project import check_cancel, project_folder_name, write_json
from .splats import _run_process

MODEL = "sam2.1_hiera_tiny"
SAM31_MODEL = "sam3.1_multiplex.pt"
SAM31_SIZE = 3_502_755_717
SAM31_SETUP = "Для матте установите SAM 3.1 через Setup-SAM31.ps1 и добавьте веса модели."
RVM_MODEL = "rvm_mobilenetv3_fp32.onnx"
RVM_SIZE = 14_975_696
RVM_SETUP = "Для матте RVM запустите Setup-RVM.ps1."
RVM_CUDA_SETUP = "Для расчёта RVM на GPU запустите Setup-RVM.ps1 -Cuda."

_MATTE_WORKERS = {
    "sam2": ("matte_worker.py", "Загрузка SAM 2.1 Tiny",
             "Для матте установите SAM 2.1 через Setup-Passes.ps1 -Matte.",
             "SAM 2.1 вернул неполную последовательность матте."),
    "sam31": ("sam31_worker.py", "Загрузка SAM 3.1", SAM31_SETUP,
              "SAM 3.1 вернул неполную последовательность матте."),
    "rvm": ("rvm_worker.py", "Загрузка RVM MobileNetV3", RVM_SETUP,
            "RVM вернул неполную последовательность матте."),
}


def matte_runtime(engine="sam2", *, device="auto"):
    runtime = ROOT / ".runtime"
    if engine == "sam31":
        python = find_runtime_python("sam31", root=ROOT, packages=("sam3", "torch"))
        override = os.environ.get("ARS_TRACK_SAM31_WEIGHTS")
        checkpoint = Path(override).expanduser() if override else runtime / "models" / SAM31_MODEL
        try:
            if python is not None and checkpoint.is_file() and checkpoint.stat().st_size == SAM31_SIZE:
                return python, checkpoint.resolve()
        except OSError:
            pass
    elif engine == "sam2":
        python = find_pass_python(ROOT, packages=("sam2", "torch"))
        checkpoint = runtime / "models" / f"{MODEL}.pt"
        if python is not None and checkpoint.is_file():
            return python, checkpoint
    elif engine == "rvm":
        checkpoint = runtime / "models" / RVM_MODEL
        roles = {"auto": ("rvm-gpu", "rvm"), "gpu": ("rvm-gpu",), "cpu": ("rvm", "rvm-gpu")}.get(device, ())
        try:
            if checkpoint.is_file() and checkpoint.stat().st_size == RVM_SIZE:
                for role in roles:
                    python = find_runtime_python(role, root=ROOT, packages=("onnxruntime", "cv2"))
                    if python is not None:
                        return python, checkpoint.resolve()
        except OSError:
            pass
    return None


@dataclass(frozen=True)
class MatteTake:
    id: str
    first: int
    last: int
    signature: str
    refine: bool

    def record(self):
        return dict(id=self.id, first=self.first, last=self.last, signature=self.signature, refine=self.refine)


@dataclass(frozen=True)
class PromptStroke:
    mode: str
    positive: bool
    radius: int
    points: tuple[tuple[float, float], ...]

    def __post_init__(self):
        if (self.mode not in ("stroke", "brush") or type(self.positive) is not bool or type(self.radius) is not int
                or not (int(self.mode == "brush") <= self.radius <= 256) or not self.points
                or any(not (0 <= x < 2**24 and 0 <= y < 2**24) for x, y in self.points)):
            raise ValueError(Message("Некорректный штрих выделения матте."))

    def record(self):
        return dict(mode=self.mode, positive=self.positive, radius=self.radius, points=self.points)


@dataclass(frozen=True)
class MattePrompts:
    points: dict = field(default_factory=dict)
    strokes: dict = field(default_factory=dict)

    def frames(self, first, last):
        return tuple(index for index in sorted(self.points.keys() | self.strokes.keys())
                     if first <= index <= last and (self.points.get(index) or self.strokes.get(index)))

    def ready(self, first, last):
        frames = self.frames(first, last)
        return bool(frames) and all(any(label for _, _, label in self.points.get(index, ()))
                                    or any(stroke.positive for stroke in self.strokes.get(index, ()))
                                    for index in frames)

    def within(self, first, last):
        return MattePrompts({index: row for index, row in self.points.items() if first <= index <= last},
                            {index: row for index, row in self.strokes.items() if first <= index <= last})

    def record(self, first=None, last=None):
        prompts = self if first is None else self.within(first, last)
        data = {"points": prompts.points}
        if prompts.strokes:
            data["strokes"] = {index: tuple(stroke.record() for stroke in row) for index, row in prompts.strokes.items()}
        return data


@dataclass(frozen=True)
class MatteRegion:
    first: int
    last: int
    prompts: MattePrompts

    def record(self):
        return {"first": self.first, "last": self.last, **self.prompts.record(self.first, self.last)}


@dataclass(frozen=True)
class ObjectMatte:
    id: str
    name: str
    points: dict
    take: MatteTake | None = None
    strokes: dict = field(default_factory=dict)
    regions: tuple[MatteRegion, ...] = ()
    pending_region: MattePrompts | None = None

    @classmethod
    def new(cls, name):
        return cls(uuid4().hex, name, {})

    def record(self):
        data = dict(id=self.id, name=self.name, **self._base_prompts.record(),
                    take=self.take.record() if self.take is not None else None)
        if self.regions:
            data["regions"] = [region.record() for region in self.regions]
        if self.adding_region:
            data["pending_region"] = self.pending_region.record()
        return data

    @property
    def adding_region(self):
        return self.pending_region is not None

    @cached_property
    def _base_prompts(self):
        return MattePrompts(self.points, self.strokes)

    @property
    def _active_prompts(self):
        return self.pending_region if self.adding_region else self._base_prompts

    @property
    def prompt_points(self):
        return self._active_prompts.points

    @property
    def prompt_strokes(self):
        return self._active_prompts.strokes

    def prompt_frames(self, first, last):
        return self._active_prompts.frames(first, last)

    def has_prompts(self, index):
        return bool(self.prompt_points.get(index) or self.prompt_strokes.get(index))

    def can_render(self, first, last):
        return self._active_prompts.ready(first, last)

    def anchors(self, first, last):
        return {index: self.points[index] for index in sorted(self.points) if first <= index <= last}

    def signature(self, first, last):
        data = self._base_prompts.record(first, last)
        regions = [region.record() for region in self.regions if region.first <= last and region.last >= first]
        if regions:
            data["regions"] = regions
        # Old point-only takes retain the exact original hash.
        document = data["points"] if len(data) == 1 else data
        return sha256(json.dumps(document, sort_keys=True).encode("utf-8")).hexdigest()

    @cached_property
    def _valid_take(self):
        return bool(self.take and self.take.signature == self.signature(self.take.first, self.take.last))

    def matches(self, first, last):
        return self._valid_take and self.take.first <= first <= last <= self.take.last

    def begin_region(self):
        return replace(self, pending_region=MattePrompts()) if self._valid_take and not self.adding_region else self

    def cancel_region(self):
        return replace(self, pending_region=None) if self.adding_region else self

    def _with_prompts(self, prompts):
        if self.adding_region:
            return replace(self, pending_region=prompts)
        return replace(self, points=prompts.points, strokes=prompts.strokes)

    def with_point(self, index, x, y, positive):
        points = self.prompt_points.get(index, ())
        updated = {**self.prompt_points, index: (*points, (x, y, int(positive)))}
        return self._with_prompts(replace(self._active_prompts, points=updated))

    def with_stroke(self, index, points, radius, positive, mode="stroke"):
        stroke = PromptStroke(mode, bool(positive), radius, tuple(tuple(xy) for xy in points))
        updated = {**self.prompt_strokes, index: (*self.prompt_strokes.get(index, ()), stroke)}
        return self._with_prompts(replace(self._active_prompts, strokes=updated))

    def without_points(self, index):
        points = {key: value for key, value in self.prompt_points.items() if key != index}
        return self._with_prompts(replace(self._active_prompts, points=points))

    def without_prompts(self, index):
        points = {key: value for key, value in self.prompt_points.items() if key != index}
        strokes = {key: value for key, value in self.prompt_strokes.items() if key != index}
        return self._with_prompts(MattePrompts(points, strokes))


def matte_root(project):
    return project.subdir("work") / "object-mattes"


def _valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{32}", value) is not None


def _load_prompts(row, size, first, last):
    width, height = size
    points = {int(frame): tuple(tuple(point) for point in items) for frame, items in row["points"].items()}
    strokes = {int(frame): tuple(PromptStroke(stroke["mode"], stroke["positive"], stroke["radius"],
                                             tuple(tuple(xy) for xy in stroke["points"])) for stroke in items)
               for frame, items in row.get("strokes", {}).items()}
    if any(not first <= index <= last for index in points.keys() | strokes.keys()):
        raise ValueError(Message("Опорный кадр объекта находится вне диапазона шота."))
    if (any(not (0 <= x < width and 0 <= y < height and label in (0, 1))
            for items in points.values() for x, y, label in items)
            or any(not (0 <= x < width and 0 <= y < height) for items in strokes.values()
                   for stroke in items for x, y in stroke.points)):
        raise ValueError(Message("Подсказка объекта находится за границей кадра."))
    return MattePrompts(points, strokes)


def load_mattes(project):
    path = matte_root(project) / "objects.json"
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        size = project.image_size
        last_frame = len(project.frames) - 1
        objects = []
        ids = set()
        for row in payload["objects"]:
            ident = row["id"]
            name = row["name"].strip()
            if not _valid_id(ident) or ident in ids or not name:
                raise ValueError(Message("Некорректное имя или идентификатор объекта."))
            ids.add(ident)
            prompts = _load_prompts(row, size, 0, last_frame)
            regions = []
            for region in row.get("regions", ()):
                first, last = region["first"], region["last"]
                if type(first) is not int or type(last) is not int or not 0 <= first <= last <= last_frame:
                    raise ValueError(Message("Некорректный диапазон области матте."))
                region_prompts = _load_prompts(region, size, first, last)
                if not region_prompts.ready(first, last):
                    raise ValueError(Message("Некорректные подсказки области матте."))
                regions.append(MatteRegion(first, last, region_prompts))
            pending = row.get("pending_region")
            if pending is not None:
                pending = _load_prompts(pending, size, 0, last_frame)
            take = MatteTake(**row["take"]) if row["take"] is not None else None
            if take and (not _valid_id(take.id) or not 0 <= take.first <= take.last <= last_frame):
                raise ValueError(Message("Некорректная последовательность матте."))
            objects.append(ObjectMatte(ident, name, prompts.points, take, prompts.strokes, tuple(regions), pending))
        return objects
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(Message("Данные матте в проекте повреждены. {0}", error)) from error


def save_mattes(project, objects):
    root = matte_root(project)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "objects.json", {"objects": [obj.record() for obj in objects]}, pretty=True)


def matte_path(root, obj, index):
    return root / obj.id / obj.take.id / f"{index:06d}.png"


def matte_take_recipe_path(root, obj):
    return matte_path(root, obj, obj.take.first).with_name("node-parameters.json")


def _copy_alpha(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _add_to_existing(root, obj, output, bounds, size, *, preview, cancel):
    from .matte_edit import load_edits, matte_patch_path, read_alpha, write_alpha

    old_take = obj.take
    edit = None if preview else load_edits(root).get(obj.id)
    first, last = bounds
    if not preview:
        first, last = min(first, old_take.first), max(last, old_take.last)
    for index in range(first, last + 1):
        check_cancel(cancel)
        target = output / f"{index:06d}.png"
        generated = bounds[0] <= index <= bounds[1]
        if not old_take.first <= index <= old_take.last:
            if not generated:
                write_alpha(target, np.zeros(size[::-1], dtype=np.uint16))
            continue
        previous = matte_path(root, obj, index)
        if not previous.is_file():
            raise RuntimeError(Message("Не найдено исходное матте на кадре {0}.", index + 1))
        addition = None
        if generated:
            original, addition = read_alpha(previous), read_alpha(target)
            if original.shape[::-1] != size or addition.shape != original.shape:
                raise RuntimeError(Message("Матте на кадре {0} имеет неверное разрешение.", index + 1))
            write_alpha(target, np.maximum(original, addition))
        else:
            _copy_alpha(previous, target)

        patch = edit.patches.get(index) if edit else None
        inherited = matte_patch_path(root, obj, patch) if patch else None
        if inherited is not None:
            directory = output / "refined-patches"
            directory.mkdir(exist_ok=True)
            destination = directory / f"{patch.id}.png"
            if addition is None:
                _copy_alpha(inherited, destination)
            else:
                refined = read_alpha(inherited)
                if refined.shape != addition.shape:
                    raise RuntimeError(Message("Правка матте имеет неверное разрешение."))
                write_alpha(destination, np.maximum(refined, addition))
    return first, last


def _matte_jobs(obj, bounds, preview):
    first, last = bounds
    if not obj.can_render(first, last):
        raise ValueError(Message("Добавьте положительную подсказку объекта (+) на каждом опорном кадре."))
    if obj.adding_region and not obj._valid_take:
        raise ValueError(Message("Сначала рассчитайте исходное матте для добавления области."))

    jobs = []
    if not obj.adding_region or not obj.matches(first, last):
        base = obj._base_prompts
        start, end = bounds
        if obj.adding_region:
            start, end = min(start, obj.take.first), max(end, obj.take.last)
        if base.ready(start, end):
            jobs.append(MatteRegion(start, end, base))
        for region in obj.regions:
            if region.first <= last and region.last >= first:
                if not preview:
                    jobs.append(region)
                elif region.prompts.ready(first, last):
                    jobs.append(MatteRegion(first, last, region.prompts))
    if obj.adding_region:
        jobs.append(MatteRegion(first, last, obj.pending_region))
    return jobs


def render_matte(project, obj, bounds, *, refine=False, edge_width=0, preview=False, progress=None, cancel=None,
                 engine="sam2", text_prompt="", downsample_ratio=0., device="auto", rebuild_take=False):
    check_cancel(cancel)
    if engine not in _MATTE_WORKERS:
        raise ValueError(Message("Неизвестный движок матте «{0}».", engine))
    worker_name, loading, setup, incomplete = _MATTE_WORKERS[engine]
    first, last = bounds
    if not 0 <= first <= last < len(project.frames):
        raise ValueError(Message("Диапазон матте выходит за границы шота."))
    text_prompt = text_prompt.strip()
    if text_prompt and engine != "sam31":
        raise ValueError(Message("Текстовая подсказка доступна в ноде «Матте SAM 3.1»."))
    if engine == "rvm":
        if obj.adding_region or refine:
            raise ValueError(Message("RVM строит исходное матте человека для всего выбранного отрезка."))
        jobs = ()
    elif text_prompt:
        if obj.adding_region:
            raise ValueError(Message("Завершите добавление области перед расчётом по текстовой подсказке."))
        jobs = ()
    else:
        jobs = _matte_jobs(obj, bounds, preview)
        if rebuild_take and obj.adding_region and not preview:
            # Rebuild the old result and the pending region in one run from
            # their stored prompts.
            pending = MatteRegion(first, last, obj.pending_region.within(first, last))
            first, last = min(first, obj.take.first), max(last, obj.take.last)
            obj = replace(obj, regions=(*obj.regions, pending), pending_region=None)
            jobs = _matte_jobs(obj, (first, last), preview)
    staged_first = min((first, *(job.first for job in jobs)))
    staged_last = max((last, *(job.last for job in jobs)))
    if engine == "rvm":
        runtime = matte_runtime(engine, device=device)
        if device == "gpu":
            setup = RVM_CUDA_SETUP
    else:
        runtime = matte_runtime() if engine == "sam2" else matte_runtime(engine)
    if runtime is None:
        raise RuntimeError(Message(setup))
    python, checkpoint = runtime
    size = tuple(project.image_size)
    root = matte_root(project)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".render-", dir=root) as temp:
        work = Path(temp)
        manifest = work / "matte.json"
        job_records = []
        for job in jobs:
            prompts = job.prompts.record(job.first, job.last)
            job_records.append({"first": job.first - staged_first, "last": job.last - staged_first,
                                **{kind: {index - staged_first: row for index, row in frames.items()}
                                   for kind, frames in prompts.items()}})
        write_json(manifest, {
            "frames": [str(project.frame_path(index)) for index in range(staged_first, staged_last + 1)],
            "size": list(size),
            "first": staged_first,
            "output_range": [first - staged_first, last - staged_first],
            "regions": job_records,
            "checkpoint": str(checkpoint),
            "refine": refine,
            "edge_width": edge_width,
            **({"text_prompt": text_prompt, "text_frame": first - staged_first} if text_prompt else {}),
            **({"downsample_ratio": downsample_ratio, "device": device} if engine == "rvm" else {}),
        })
        worker = Path(__file__).with_name(worker_name)
        if progress:
            progress(Message(loading))
        _run_process([str(python), "-X", "utf8", str(worker), str(manifest)], work,
                     work / "matte.log", cancel, progress)
        output = work / "alpha"
        expected = {f"{index:06d}.png" for index in range(first, last + 1)}
        if {path.name for path in output.glob("*.png") if path.stat().st_size > 0} != expected:
            raise RuntimeError(Message(incomplete))
        check_cancel(cancel)
        if obj.adding_region:
            first, last = _add_to_existing(root, obj, output, bounds, size, preview=preview, cancel=cancel)
        if preview:
            return (output / f"{first:06d}.png").read_bytes()
        if obj.adding_region:
            region = MatteRegion(*bounds, obj.pending_region.within(*bounds))
            obj = replace(obj, regions=(*obj.regions, region), pending_region=None)
        take = MatteTake(uuid4().hex, first, last, obj.signature(first, last), refine)
        parent = root / obj.id
        parent.mkdir(exist_ok=True)
        check_cancel(cancel)
        output.rename(parent / take.id)
    return replace(obj, take=take)


def write_matte_sequences(stage, root, objects, frames, lenses=None, *, frames_dir=None,
                         all_objects=None, progress=None, cancel=None):
    from .exporter import _write_image
    from .matte_edit import MatteProcessor, load_edits

    maps = {}
    sequences = []
    models = set()
    paths = {frame.get("plate_index", frame["index"]): frames_dir / frame["file_name"]
             for frame in frames} if frames_dir is not None else {}
    processor = MatteProcessor(root, paths, all_objects or objects, load_edits(root))
    for number, obj in enumerate(objects, 1):
        folder = f"{number:02d}-{project_folder_name(obj.name)}"
        directory = stage / "mattes" / folder
        directory.mkdir(parents=True)
        tuned = False
        for row, frame in enumerate(frames, 1):
            check_cancel(cancel)
            index = frame.get("plate_index", frame["index"])
            source = matte_path(root, obj, index)
            target = directory / source.name
            lens = None
            if lenses is not None:
                camera_id = frame.get("render_camera_id")
                lens = lenses.get(camera_id)
                if lens is None:
                    raise RuntimeError(Message("На кадре {0} нужна калибровка для исправления матте.", index + 1))
            edited = processor.has_edits(obj, index)
            tuned |= edited
            if not edited and (lens is None or not lens.needs_remap):
                shutil.copyfile(source, target)
            else:
                alpha = processor.render(obj, index)
                if lens is not None and lens.needs_remap:
                    if camera_id not in maps:
                        maps[camera_id] = lens.undistort_map()
                    if alpha.shape != (lens.height, lens.width):
                        raise RuntimeError(Message("Повреждено матте объекта «{0}» на кадре {1}.", obj.name, index + 1))
                    alpha = cv2.remap(alpha, *maps[camera_id], cv2.INTER_LINEAR)
                _write_image(target, alpha, (cv2.IMWRITE_PNG_COMPRESSION, 3))
            if progress and (row == 1 or row == len(frames) or row % 10 == 0):
                progress(Message("Матте «{0}» · {1} / {2}", obj.name, row, len(frames)))
        try:
            recipe = json.loads(matte_take_recipe_path(root, obj).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recipe = None
        engine = recipe.get("engine") if isinstance(recipe, dict) else None
        model = Path(SAM31_MODEL).stem if engine == "sam31" else Path(RVM_MODEL).stem if engine == "rvm" else MODEL
        models.add(model)
        sequences.append({"name": obj.name, "id": obj.id, "sequence": f"mattes/{folder}/{{plate_index:06d}}.png",
                          "edge_refinement": "closed_form" if obj.take.refine else "subpixel",
                          "tuned": tuned, "model": model})
    return {"space": "undistorted" if lenses is not None else "original",
            "format": "PNG uint16 grayscale; 0 = background; 65535 = foreground",
            "model": "mixed" if len(models) > 1 else next(iter(models), MODEL), "objects": sequences}


def export_original_matte(project, obj, bounds, destination, *, progress=None, cancel=None):
    first, last = bounds
    if not obj.matches(first, last):
        raise ValueError(Message("Сначала рассчитайте матте для выбранного диапазона."))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".matte-export-", dir=destination.parent) as temp:
        stage = Path(temp)
        frames = project._frames_in_range(first, last)
        metadata = write_matte_sequences(stage, matte_root(project), (obj,), frames,
                                         frames_dir=project.frames_dir, all_objects=load_mattes(project),
                                         progress=progress, cancel=cancel)
        write_json(stage / "mattes.json", {**metadata, "fps": project.fps, "resolution": list(project.image_size),
                                          "tracking_range": [first, last]}, pretty=True)
        check_cancel(cancel)
        stage.rename(destination)
    return destination
