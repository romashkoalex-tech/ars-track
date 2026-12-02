"""Prepare a solved shot and publish its Gaussian scene from a local GPU engine."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import deque
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .camera_gaps import INTERPOLATED_POSE
from .i18n import Message
from .job_preview import JobFrame
from .local_tools import ROOT as APP_ROOT, find_brush, find_runtime_python, find_spirula
from .project import write_json
from .worker_messages import worker_error


GSPLAT_CACHE_VERSION = 1
BRUSH_CACHE_VERSION = 1
SPIRULA_CACHE_VERSION = 2
SPLAT_ENGINES = (("Авто", "auto"), ("gsplat (CUDA)", "gsplat"),
                 ("Spirula (Vulkan)", "spirula"), ("Brush (wgpu)", "brush"))
ENGINE_NAMES = {"gsplat": "gsplat", "spirula": "Spirula", "brush": "Brush"}
SPLAT_REPRESENTATIONS = (("3DGS · Объём", "3dgs"), ("2DGS · Поверхность", "2dgs"))
SURFACE_ENGINE_ERROR = "Для обучения 2DGS выберите Spirula (Vulkan), gsplat (CUDA) или «Авто»."
RECONSTRUCTION_MODES = (
    ("Обычная (настраиваемая)", "custom"),
    ("Быстрое превью", "preview"),
    ("Детальная реконструкция", "detailed"),
)
TRAINING_SIZES = tuple((f"{size} px", size) for size in (640, 960, 1280, 1600, 1920, 2160, 2560, 3840))
PRESETS = {
    "preview": {"steps": 600, "max_splats": 60000, "max_side": 640, "max_frames": 48},
    "detailed": {"steps": 12000, "max_splats": 600000, "max_side": 2160, "max_frames": 240},
}


@lru_cache(maxsize=1)
def _nvidia_compute_capabilities() -> frozenset[str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    return frozenset(line.strip() for line in result.stdout.splitlines())


def find_gsplat_python(root: Path | None = None) -> Path | None:
    """Locate the isolated CUDA runtime shipped beside the application."""
    override = os.environ.get("CAMTRACK_GSPLAT_PYTHON")
    if override and (python := Path(override).expanduser()).is_file():
        return python.absolute()
    if sys.platform == "darwin":
        return None
    root = APP_ROOT if root is None else root
    packages = ("gsplat", "torch")
    legacy = find_runtime_python("gsplat", root=root, packages=packages)
    blackwell = find_runtime_python("gsplat-blackwell", root=root, packages=packages)
    if blackwell is not None and (legacy is None or "12.0" in _nvidia_compute_capabilities()):
        return blackwell
    return legacy


def splat_engine_installed(engine: str, representation: str = "3dgs") -> bool:
    return bool(
        (engine in ("auto", "spirula") and find_spirula())
        or (engine in ("auto", "gsplat") and find_gsplat_python())
        or (engine in ("auto", "brush") and representation == "3dgs" and find_brush())
    )


def reconstruction_settings(preset="custom", *, steps=1500, max_splats=150000, max_side=960, max_frames=100):
    if preset in PRESETS:
        return {"preset": preset, **PRESETS[preset]}
    return {"preset": preset, "steps": steps, "max_splats": max_splats,
            "max_side": max_side, "max_frames": max_frames}


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise InterruptedError(Message("Операция со сплатами отменена."))


def _report(progress, message: str) -> None:
    if progress is not None:
        progress(message)


def _read_image(path: Path, flags: int) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise RuntimeError(Message("Не удалось прочитать изображение: {0}", path))
    return image


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise RuntimeError(Message("Не удалось сохранить изображение: {0}", path))
    data.tofile(path)


def _mask_file(masks_dir: Path | None, file_name: str) -> Path | None:
    if masks_dir is None:
        return None
    name = Path(file_name)
    for suffix in (name.name + ".png", name.stem + ".png"):
        candidate = masks_dir / suffix
        if candidate.is_file():
            return candidate
    return None


def _cv_camera(camera: dict) -> tuple[np.ndarray, np.ndarray, bool]:
    model = camera["model"]
    p = camera["params"]
    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL",
                 "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}:
        focal, cx, cy = p[:3]
        fx = fy = focal
        distortion = list(p[3:])
    elif model in {"PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"}:
        fx, fy, cx, cy = p[:4]
        distortion = list(p[4:])
    else:
        raise RuntimeError(Message("Модель объектива {0} не поддерживается сплат-реконструкцией.", model))

    fisheye = model.endswith("FISHEYE")
    if not distortion:
        distortion = [0.0] * 4
    elif model in {"SIMPLE_RADIAL", "RADIAL"} or fisheye:
        distortion = (distortion + [0.0] * 4)[:4]
    # The center of the first pixel is (0.5, 0.5) in COLMAP and (0, 0) in OpenCV.
    matrix = np.array([[fx, 0, cx - .5], [0, fy, cy - .5], [0, 0, 1]], dtype=np.float64)
    return matrix, np.asarray(distortion, dtype=np.float64), fisheye


def _rectifier(camera: dict, max_side: int, source_size: tuple[int, int] | None = None):
    native = (camera["width"], camera["height"])
    source_width, source_height = source_size or native
    matrix, distortion, fisheye = _cv_camera(camera)
    # Preserve centers when the tracked and decoded resolutions differ.
    matrix[:2, 2] += .5
    matrix[:2] *= np.array([[source_width / native[0]], [source_height / native[1]]])
    ratio = min(1.0, max_side / max(source_width, source_height))
    size = (max(1, round(source_width * ratio)), max(1, round(source_height * ratio)))
    target = matrix.copy()
    target[:2] *= np.array([[size[0] / source_width], [size[1] / source_height]])
    target_corner = target.copy()
    matrix[:2, 2] -= .5
    target[:2, 2] -= .5
    if fisheye:
        maps = cv2.fisheye.initUndistortRectifyMap(
            matrix, distortion, np.eye(3), target, size, cv2.CV_32FC1
        )
    else:
        maps = cv2.initUndistortRectifyMap(matrix, distortion, None, target, size, cv2.CV_32FC1)
    valid = (maps[0] >= -.5) & (maps[0] < source_width - .5)
    valid &= (maps[1] >= -.5) & (maps[1] < source_height - .5)
    return size, target, target_corner, maps, valid


def _prepare_image(path: Path, map_data, mask_path: Path | None, image: np.ndarray | None = None):
    image = _read_image(path, cv2.IMREAD_COLOR) if image is None else image
    _, _, _, maps, valid = map_data
    rectified = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = valid
    if mask_path is not None:
        raw_mask = _read_image(mask_path, cv2.IMREAD_GRAYSCALE)
        if raw_mask.shape != image.shape[:2]:
            raw_mask = cv2.resize(raw_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        rectified_mask = cv2.remap(raw_mask, *maps, interpolation=cv2.INTER_NEAREST)
        mask = valid & (rectified_mask > 127)
    return rectified, mask


def _scene_frames(solution: dict, max_frames: int) -> list[dict]:
    registered = [
        frame for frame in solution.get("frames", [])
        if frame.get("world_from_camera") is not None and frame.get("camera_id") is not None
        and frame.get("pose_source") != INTERPOLATED_POSE
    ]
    count = min(len(registered), max_frames)
    if count < 4:
        raise RuntimeError(Message("Для построения сплат-сцены нужны как минимум четыре решённых кадра."))
    return [registered[index] for index in np.linspace(0, len(registered) - 1, count, dtype=int)]


def _source_plates(frames_dir, frames, cancel, *, check_source=False):
    for frame in frames:
        _check_cancel(cancel)
        file_name = frame["file_name"]
        if Path(file_name).name != file_name:
            raise RuntimeError(Message("Недопустимое имя кадра: {0}", file_name))
        path = frames_dir / file_name
        stamp = path.stat() if check_source else None
        image = _read_image(path, cv2.IMREAD_COLOR)
        if stamp is not None:
            current = path.stat()
            if (stamp.st_size, stamp.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
                raise RuntimeError(Message("Кадры или маски изменились во время обучения сплатов."))
        yield frame, path, image, stamp


def _rectify_sky(mask, map_data, source_size):
    mx, my = map_data[3]
    h, w = mask.shape
    width, height = source_size
    if (w, h) != source_size:
        mx = (mx + .5) * (w / width) - .5
        my = (my + .5) * (h / height) - .5
    return cv2.remap(mask, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) != 0


def _stage_dataset(solution: dict, frames_dir: Path, dataset: Path, frames: list[dict],
                   masks_dir: Path | None, max_side: int, initial_points: int, progress, cancel, *,
                   sky_masks: Path | None = None, sky_cache: Path | None = None) -> tuple[list[dict], dict]:
    points = [point for point in solution.get("points", []) if np.isfinite(point["xyz"]).all()]
    if len(points) < 8:
        raise RuntimeError(Message("Слишком мало надёжных 3D-точек для инициализации сплатов."))
    images, masks = dataset / "images", dataset / "masks"
    images.mkdir(parents=True)
    masks.mkdir()

    source = _source_plates(frames_dir, frames, cancel, check_source=sky_cache is not None and sky_masks is not None)
    if sky_masks is not None:
        from .splat_sky import SkyObservations, label_sky

        sky_masks.mkdir()
        (dataset / "sky").mkdir()
        observations = SkyObservations()
        plates = label_sky(source, sky_cache, cancel)
        _report(progress, Message("Расчёт масок неба…"))
    else:
        plates = ((frame, image, None) for frame, _, image, _ in source)

    views = []
    sky_pixels = 0
    rectifiers: dict[tuple, tuple] = {}
    for row, (frame, image, sky) in enumerate(plates, 1):
        file_name = frame["file_name"]
        path = frames_dir / file_name
        source_size = (image.shape[1], image.shape[0])
        camera_id = str(frame["camera_id"])
        camera = solution["cameras"][camera_id]
        key = (camera_id, *source_size)
        if key not in rectifiers:
            if len(rectifiers) >= 4:
                rectifiers.pop(next(iter(rectifiers)))
            rectifiers[key] = _rectifier(camera, max_side, source_size)
        map_data = rectifiers[key]
        image, mask = _prepare_image(path, map_data, _mask_file(masks_dir, file_name), image)
        empty_sky = None
        if sky is not None and sky.any():
            empty_sky = mask & _rectify_sky(sky, map_data, source_size)
            mask = mask & ~empty_sky
        if mask.any():
            name = f"{row:06d}.png"
            _write_png(images / name, image)
            mask_name = None
            if not mask.all():
                _write_png(masks / name, mask.astype(np.uint8) * 255)
                mask_name = f"masks/{name}"
            view = {
                "index": frame["index"],
                "plate_index": frame.get("plate_index", frame["index"]),
                "image": f"images/{name}",
                "mask": mask_name,
                "size": list(map_data[0]),
                "intrinsics": map_data[2].tolist(),
                "world_to_camera": np.linalg.inv(np.asarray(frame["world_from_camera"], dtype=np.float64)).tolist(),
            }
            if sky is not None:
                observations.add(frame, camera, sky)
                _write_png(sky_masks / f"{view['plate_index']:06d}.png", sky * 255)
            if empty_sky is not None and empty_sky.any():
                view["sky"] = f"sky/{name}"
                _write_png(dataset / view["sky"], empty_sky.astype(np.uint8) * 255)
                sky_pixels += int(empty_sky.sum())
            views.append(view)
        if row == 1 or row == len(frames) or row % 15 == 0:
            _report(progress, Message("Подготовка кадров для сплатов · {0}/{1}", row, len(frames)))

    if len(views) < 4:
        raise RuntimeError(Message("После применения масок осталось меньше четырёх кадров для обучения сплатов."))
    sky_stats = {}
    if sky_masks is not None:
        rejected = observations.rejected()
        retained = [point for point in points if point.get("id") not in rejected]
        sky_stats = {"sky_seed_points_removed": len(points) - len(retained), "sky_excluded_pixels": sky_pixels}
        points = retained
        if len(points) < 8:
            raise RuntimeError(Message("После исключения неба осталось слишком мало 3D-точек для сплатов."))
    if len(points) > initial_points:
        indices = np.linspace(0, len(points) - 1, initial_points, dtype=int)
        points = [points[index] for index in indices]
    np.savez(dataset / "initial.npz", xyz=np.asarray([point["xyz"] for point in points], dtype=np.float32),
             rgb=np.clip([point.get("rgb", (128, 128, 128)) for point in points], 0, 255).astype(np.uint8))
    # Brush's evaluation split uses the first image by filename. Keep the same
    # middle viewpoint that gsplat selects while preserving manifest order.
    preview = views[len(views) // 2]
    for asset in ("image", "mask", "sky"):
        if preview.get(asset) is not None:
            path = dataset / preview[asset]
            named_first = path.rename(path.with_name("000000.png"))
            preview[asset] = named_first.relative_to(dataset).as_posix()
    write_json(dataset / "manifest.json", {"frames": views})
    return views, sky_stats


def _progress_line(line):
    if line.startswith(("SAM 2.1 · ", "SAM 2.1 Tiny · ", "SAM 3.1 · ", "RVM · ", "Video Depth Anything · ",
                        "PyMatting · ", "Open3D · ")):
        return line
    training = re.match(r"gsplat · step (\d+)/(\d+) · (\d+)", line)
    if training:
        return Message("gsplat · шаг {0}/{1} · {2:,} гауссиан", *map(int, training.groups()))
    spirula = re.match(r"step\s+(\d+)\s*/\s*(\d+).*?\bsplats\s+(\d+)\b", line)
    if spirula:
        return Message("Spirula · шаг {0}/{1} · {2:,} гауссиан", *map(int, spirula.groups()))
    rendering = re.match(r"gsplat · render (\d+)/(\d+)", line)
    if rendering:
        return Message("gsplat · рендер {0}/{1}", *map(int, rendering.groups()))
    brush = re.search(r"\b(?:Train(?:ing)?|Eval) iter(?:ation)? (\d+)", line)
    if brush:
        return Message("Brush · шаг {0}", int(brush[1]))
    step = re.search(r"\b(?:step|iter(?:ation)?)\s*[:= ]\s*(\d+)\b", line, re.IGNORECASE)
    if step:
        return Message("Обучение сплатов · шаг {0}", step[1])
    return None


def _run_process(command: list[str], cwd: Path, log: Path, cancel, progress=None, env=None, *,
                 observe=None, timeout=None) -> None:
    ignore_escape = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
    recent = deque(maxlen=12)
    failure = None
    partial = b""
    with log.open("wb") as output:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=env,
        )
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            with log.open("rb") as reader:
                while True:
                    _check_cancel(cancel)
                    code = process.poll()
                    if code is None and deadline is not None and time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, timeout)
                    if observe:
                        observe()
                    data = reader.read(32768)
                    if data or (partial and code is not None):
                        lines = (partial + data).splitlines(keepends=True)
                        partial = b""
                        if data and lines and not lines[-1].endswith((b"\r", b"\n")):
                            partial = lines.pop()
                        update = None
                        for raw in lines:
                            line = ignore_escape.sub("", raw.decode("utf-8", errors="replace")).strip()
                            if line:
                                recent.append(line)
                                failure = worker_error(line) or failure
                                update = _progress_line(line) or update
                        if update is not None:
                            _report(progress, update)
                    if code is not None and not data:
                        break
                    if code is None:
                        time.sleep(.25)
        finally:
            if process.poll() is None:
                _stop_worker(process)
    if code != 0:
        if failure is not None:
            raise RuntimeError(failure)
        detail = " ".join(recent)[-2200:]
        raise RuntimeError(Message("{0} завершился с кодом {1}. {2}", Path(command[0]).name, code, detail))


def _stop_worker(process: subprocess.Popen) -> None:
    if sys.platform == "win32":
        # The venv launcher starts another Python process that inherits the open log handle.
        taskkill = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/taskkill.exe"
        try:
            subprocess.run([str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _training_preview(rendered: Path, frames: list[dict], steps: int, live):
    indices = {frame["plate_index"] for frame in frames}
    last = -1

    def observe():
        nonlocal last
        try:
            record = json.loads((rendered / "preview.json").read_text(encoding="utf-8"))
            step, index = record["step"], record["index"]
            name = record.get("file", "preview.png")
            if not last < step <= steps or index not in indices or Path(name).name != name:
                return
            data = (rendered / name).read_bytes()
        except (OSError, ValueError, TypeError, KeyError):
            return
        if data.endswith(b"IEND\xaeB\x60\x82"):
            last = step
            live(JobFrame(index, Message("gsplat · шаг {0}/{1}", step, steps), png=data))

    return observe


def _count_gaussians(path: Path) -> int:
    count = 0
    properties = set()
    with path.open("rb") as stream:
        if (stream.readline().strip() != b"ply"
                or stream.readline().split() != [b"format", b"binary_little_endian", b"1.0"]):
            raise RuntimeError(Message("Неверный заголовок Gaussian PLY."))
        vertex = False
        while stream.tell() <= 32768 and (line := stream.readline(2048)):
            parts = line.split()
            if len(parts) == 3 and parts[:2] == [b"element", b"vertex"]:
                count = int(parts[2])
                vertex = True
            elif parts[:1] == [b"element"]:
                vertex = False
            elif vertex and parts[:1] == [b"property"]:
                if len(parts) != 3 or parts[1] not in {b"float", b"float32"}:
                    raise RuntimeError(Message("Неверный заголовок Gaussian PLY."))
                properties.add(parts[2])
            elif parts == [b"end_header"]:
                break
        else:
            raise RuntimeError(Message("Неверный заголовок Gaussian PLY."))
        body_start = stream.tell()
    required = {name.encode("ascii") for name in (
        "x", "y", "z", "opacity", *(f"scale_{i}" for i in range(3)),
        *(f"rot_{i}" for i in range(4)), *(f"f_dc_{i}" for i in range(3)),
    )}
    if count <= 0 or not required <= properties:
        raise RuntimeError(Message("В экспортированном файле PLY нет обученных гауссиан."))
    if path.stat().st_size != body_start + len(properties) * 4 * count:
        raise RuntimeError(Message("Файл Gaussian PLY записан не полностью."))
    return count


@contextmanager
def _training_workspace(parent: Path):
    directory = tempfile.TemporaryDirectory(prefix=".splat-training-", dir=parent)
    try:
        yield Path(directory.name)
    finally:
        # CUDA teardown can briefly hold inherited handles after taskkill returns.
        for attempt in range(21):
            try:
                directory.cleanup()
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) != 32 or attempt == 20:
                    raise
                time.sleep(.25)


def _probe_spirula(executable: Path, work: Path, cancel, representation: str) -> None:
    # Spirula lists the selected Vulkan device before attempting to load the dataset.
    # An empty dataset lets us check selection without reserving training memory.
    dataset = work / "spirula-device-probe"
    dataset.mkdir(exist_ok=True)
    log = work / "spirula-device.log"
    device = os.environ.get("SPIRULA_DEVICE", "").strip() or "auto"
    try:
        _run_process([str(executable), "--lang", "en", "train", "--data", str(dataset),
                      "--device", device, "--primitive", representation, "--disable-viewer", "1",
                      "--num-iterations", "1"], work, log, cancel, timeout=20)
    except RuntimeError:
        output = log.read_text(encoding="utf-8", errors="replace")
        if (re.search(r"^\s*\*\s+\[\d+\]\s+\S", output, re.M)
                and "does not look like a supported dataset" in output):
            return
        raise
    raise RuntimeError(Message("Spirula не подтвердил выбор устройства Vulkan."))


def _select_engine(engine: str, work: Path, progress, cancel, *, representation="3dgs") -> tuple[str, Path]:
    _check_cancel(cancel)
    if engine == "brush" and representation == "2dgs":
        raise ValueError(Message(SURFACE_ENGINE_ERROR))
    cuda_error = vulkan_error = None
    if engine in ("auto", "gsplat") and (python := find_gsplat_python()) is not None:
        _report(progress, Message("Проверка CUDA для gsplat…"))
        probe_log = work / "gsplat-probe.log"
        try:
            probe = "--probe-2dgs" if representation == "2dgs" else "--probe"
            _run_process([str(python), "-X", "utf8", "-m", "camtrack.gsplat_worker", probe],
                         APP_ROOT, probe_log, cancel, timeout=30)
            device = json.loads(probe_log.read_text(encoding="utf-8").splitlines()[-1])
            if device.get("backend") != "gsplat" or not device.get("cuda_version"):
                raise ValueError(Message("Проверка CUDA-рендера gsplat завершилась ошибкой."))
        except InterruptedError:
            raise
        except (OSError, RuntimeError, ValueError, IndexError, AttributeError, subprocess.TimeoutExpired) as exc:
            cuda_error = exc
        else:
            return "gsplat", python
    if engine == "gsplat":
        if cuda_error is not None:
            raise RuntimeError(Message("Не удалось запустить gsplat с CUDA. {0}", cuda_error)) from cuda_error
        raise RuntimeError(Message("Среда gsplat не найдена. Запустите Setup.ps1 из папки приложения."))
    if engine in ("auto", "spirula") and (spirula := find_spirula()) is not None:
        _report(progress, Message("Проверка Vulkan для Spirula…"))
        try:
            _probe_spirula(spirula, work, cancel, representation)
        except InterruptedError:
            raise
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            vulkan_error = exc
        else:
            return "spirula", spirula
    if engine == "spirula":
        if vulkan_error is not None:
            raise RuntimeError(Message("Не удалось запустить Spirula с Vulkan. {0}", vulkan_error)) from vulkan_error
        raise RuntimeError(Message("Spirula не найден. Запустите Setup.ps1 или задайте SPIRULA_EXECUTABLE."))
    if representation == "3dgs" and (brush := find_brush()) is not None:
        if cuda_error is not None or vulkan_error is not None:
            _report(progress, Message("Выбран резервный движок Brush."))
        return "brush", brush
    if engine == "brush":
        raise RuntimeError(Message("Brush не найден. Укажите исполняемый файл в BRUSH_EXECUTABLE."))
    details = " · ".join(str(error) for error in (vulkan_error, cuda_error) if error is not None)
    if representation == "2dgs":
        raise RuntimeError(Message("Для обучения 2DGS нужен доступный Spirula (Vulkan) или gsplat (CUDA). {0}", details))
    raise RuntimeError(Message("Не удалось выбрать движок сплатов. Установите Spirula, gsplat или Brush. {0}", details))


def _train_gsplat(python, dataset, views, rendered, work, log, *, steps, max_splats, preset, representation,
                  progress, cancel, live):
    request = work / "train.json"
    write_json(request, {"dataset": str(dataset), "output": str(rendered),
                         "steps": steps, "max_splats": max_splats, "preset": preset,
                         "representation": representation, "live": live is not None})
    command = [str(python), "-X", "utf8", "-u", "-m", "camtrack.gsplat_worker", str(request)]
    observer = _training_preview(rendered, views, steps, live) if live is not None else None
    _run_process(command, APP_ROOT, log, cancel, progress, observe=observer)
    result = rendered / "result.json"
    if not result.is_file():
        raise RuntimeError(Message("Движок {0} завершил обучение без результата.", "gsplat"))
    return json.loads(result.read_text(encoding="utf-8"))


def build_splats(
    solution: dict,
    frames_dir: Path,
    out_dir: Path,
    *,
    engine: str = "auto",
    representation: str = "3dgs",
    preset: str = "custom",
    max_splats: int = 150000,
    steps: int = 1500,
    masks_dir: Path | None = None,
    max_side: int = 960,
    max_frames: int = 100,
    exclude_sky: bool = False,
    sky_cache: Path | None = None,
    progress=None,
    cancel=None,
    live=None,
) -> dict:
    """Train in the COLMAP world coordinates and publish only completed results."""
    _check_cancel(cancel)
    if (engine not in {"auto", *ENGINE_NAMES} or representation not in {"3dgs", "2dgs"}
            or preset not in {"custom", *PRESETS} or not 1 <= steps <= 30000
            or not 100 <= max_splats <= 1000000 or not 64 <= max_side <= 3840 or not 4 <= max_frames <= 1000):
        raise ValueError(Message("Некорректные параметры построения сплат-сцены."))
    if representation == "2dgs" and engine == "brush":
        raise ValueError(Message(SURFACE_ENGINE_ERROR))
    frames = _scene_frames(solution, max_frames)
    out_dir = Path(out_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = Path(frames_dir).resolve()
    masks_dir = Path(masks_dir) if masks_dir is not None else None
    with _training_workspace(out_dir.parent) as work:
        backend, executable = _select_engine(engine, work, progress, cancel, representation=representation)
        label = ENGINE_NAMES[backend]
        dataset, rendered = work / "dataset", work / "export"
        rendered.mkdir()
        seed_limit = {"preview": 15000, "custom": 30000, "detailed": 120000}[preset]
        sky_masks = work / "sky-masks" if exclude_sky else None
        views, sky_stats = _stage_dataset(
            solution, frames_dir, dataset, frames, masks_dir, max_side,
            min(max_splats // 2, seed_limit), progress, cancel,
            sky_masks=sky_masks, sky_cache=Path(sky_cache) if sky_cache is not None else None,
        )
        log = work / f"{backend}.log"
        _report(progress, Message("Обучение сплат-сцены · {0} · {1:,} шагов · {2} кадров", label, steps, len(views)))
        options = dict(steps=steps, max_splats=max_splats, preset=preset, progress=progress, cancel=cancel, live=live)
        if backend == "gsplat":
            training = _train_gsplat(executable, dataset, views, rendered, work, log,
                                     representation=representation, **options)
        elif backend == "spirula":
            from .spirula_training import train_spirula

            training = train_spirula(executable, dataset, views, rendered, log, max_side=max_side,
                                      representation=representation, **options)
        else:
            from .brush_training import train_brush

            training = train_brush(executable, dataset, views, rendered, log, max_side=max_side, **options)
        scene, preview = rendered / "scene.ply", rendered / "preview.png"
        if not all(path.is_file() for path in (scene, preview)):
            raise RuntimeError(Message("Движок {0} завершил обучение без результата.", label))
        count = _count_gaussians(scene)
        if count > max_splats:
            raise RuntimeError(Message("Движок {0} превысил заданный лимит гауссиан.", label))
        _check_cancel(cancel)
        artifacts = {"ply": scene.name, "preview": preview.name, "metadata": "scene.json", "log": log.name}
        record = {
            **training,
            **artifacts,
            "backend": backend,
            "representation": representation,
            "preset": preset,
            "gaussians": count,
            "steps": steps,
            "max_splats": max_splats,
            "max_frames": max_frames,
            "resolution_limit": max_side,
            "staged_frame_count": len(views),
            "source_solve_token": solution.get("solve_token") or solution.get("graph_signature"),
            "world_from_splats": np.eye(4, dtype=int).tolist(),
        }
        staged = work / "scene"
        staged.mkdir()
        for path in (scene, preview, log):
            path.replace(staged / path.name)
        if sky_masks is not None:
            from .sky_segmentation import SKY_MODEL_ID

            name = f"sky-masks-{uuid4().hex[:12]}"
            sky_masks.replace(staged / name)
            artifacts["sky_masks"] = name
            record.update(sky_stats, sky_masks=name, sky_mask_enabled=True, sky_mask_model=SKY_MODEL_ID,
                          sky_mask_frames=[view["plate_index"] for view in views],
                          sky_training="ignore" if backend == "brush" else "empty")
        write_json(staged / artifacts["metadata"], record, pretty=True)
        _check_cancel(cancel)
        if out_dir.is_dir():
            if sky_masks is not None:
                (staged / artifacts["sky_masks"]).replace(out_dir / artifacts["sky_masks"])
            for name in artifacts.values():
                if (staged / name).is_file():
                    (staged / name).replace(out_dir / name)
        else:
            staged.replace(out_dir)
        record.update({key: str(out_dir / name) for key, name in artifacts.items()})
    _report(progress, Message("Сплат-сцена сохранена: {0:,} гауссиан", count))
    return record
