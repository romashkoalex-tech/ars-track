"""Calibrated splat renders shared by compositing, depth nodes and surface fusion."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import re
import subprocess
from threading import Event, Lock
from zipfile import BadZipFile

import cv2
import numpy as np

from .graph_frames import clip_renderer
from .graph_shot import _effective_masks, _file_stamp, _require_same_shot
from .gsplat_render import splat_metadata
from .i18n import Message
from .local_tools import app_worker_python
from .project import check_cancel, read_gray, report, write_json
from .splats import APP_ROOT, _mask_file, _run_process, _training_workspace, find_gsplat_python


GPU_OPTIONS = (("Авто · все доступные GPU", "auto"), ("Одна видеокарта", "single"), ("Процессор", "cpu"))
RENDER_SIZES = (("Разрешение футажа", 0), *((f"{size} px", size) for size in (640, 960, 1280, 1920, 2560, 3840)))
MIN_DEPTH_ALPHA = .25
SURFACE_DEPTH_ALPHA = .55
DEPTH_FILTERS = (("Поверхность", "surface"), ("Исходный Z", "raw"))
FEATURE_LIMIT = 32
_FEATURE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,30}\Z")


def validate_scene(camera, scene):
    if scene.clip is not None:
        _require_same_shot(camera.clip, scene.clip)
    source = (scene.info or {}).get("source_solve_token")
    solve = camera.solution.get("solve_token") or camera.solution.get("graph_signature")
    if source is not None and source not in (solve, camera.solution.get("splat_source_solve_token")):
        raise ValueError(Message("Сплат-сцена обучена для другого решения камеры."))
    if not scene.path.is_file():
        raise FileNotFoundError(Message("Файл сплат-сцены не найден."))


def render_size(source_size, max_side):
    scale = min(1., max_side / max(source_size)) if max_side else 1.
    return tuple(max(1, round(axis * scale)) for axis in source_size)


def _select_solved_views(project, optics, max_frames):
    first, last = project.tracking_range
    selected = sorted((index, frame) for index, frame in optics._solved.items()
                      if first <= index <= last and frame.get("world_from_camera") is not None)
    if max_frames is not None and len(selected) > max_frames:
        selected = [selected[i] for i in np.linspace(0, len(selected) - 1, max_frames, dtype=int)]
    if not selected:
        raise ValueError(Message("В выбранном диапазоне нет решённых кадров для рендера сплатов."))
    return selected


def _prepare_views(camera, max_side, max_frames, cancel):
    clip = replace(camera.clip, camera=camera)
    optics = clip_renderer(clip)
    source_size = clip.project.image_size
    size = render_size(source_size, max_side)
    selected = _select_solved_views(clip.project, optics, max_frames)
    points = np.asarray([point["xyz"] for point in camera.solution.get("points", ())],
                        dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) > 20000:
        points = points[::(len(points) + 19999) // 20000]

    frames, masks = [], {}
    for index, frame in selected:
        check_cancel(cancel)
        lens = optics._lens_at(index)
        if lens is None:
            continue
        lens_id = optics._camera(index)
        if lens_id not in masks:
            mask = None
            if lens.needs_remap:
                x, y = lens.undistort_map()
                if size != source_size:
                    x = cv2.resize(x, size, interpolation=cv2.INTER_LINEAR)
                    y = cv2.resize(y, size, interpolation=cv2.INTER_LINEAR)
                mask = (x >= -.5) & (x < lens.width - .5) & (y >= -.5) & (y < lens.height - .5)
            masks[lens_id] = mask
        raster = lens.render.copy()
        raster[:2, 2] += .5
        raster[:2] *= (np.asarray(size) / np.asarray(source_size))[:, None]
        center = raster.copy()
        center[:2, 2] -= .5
        transform = np.linalg.inv(np.asarray(frame["world_from_camera"], dtype=np.float64))
        z = (points * transform[2, :3]).sum(axis=1) + transform[2, 3]
        positive = z[z > 1e-10]
        if len(positive):
            lo, hi = np.percentile(positive, (1, 99))
            near = max(float(lo) * .01, 1e-8)
            far = max(float(hi) * 5., near * 10.)
        else:
            near, far = 1e-6, 1e6
        frames.append({"index": index, "size": list(size), "lens_id": lens_id,
                       "camera_matrix": center.tolist(), "raster_matrix": raster.tolist(),
                       "world_to_camera": transform.tolist(), "near": near, "far": far})
    if not frames:
        raise ValueError(Message("В выбранном диапазоне нет решённых кадров для рендера сплатов."))
    return frames, masks


def read_feature_names(path, scene):
    if path is None:
        return []
    from plyfile import PlyData, PlyParseError

    try:
        count = PlyData.read(str(scene.path))["vertex"].count
        with np.load(path, allow_pickle=False) as data:
            values = data["features"]
            if (values.ndim != 2 or values.shape[0] != count
                    or values.dtype.kind not in "fiu" or not 1 <= values.shape[1] <= FEATURE_LIMIT):
                raise ValueError()
            values = values.astype(np.float32, copy=False)
            if not np.isfinite(values).all():
                raise ValueError()
            names = (data["names"].tolist() if "names" in data.files
                     else [f"channel_{i + 1}" for i in range(values.shape[1])])
            if (not isinstance(names, list) or len(names) != values.shape[1]
                    or any(not isinstance(name, str) or not _FEATURE_NAME.fullmatch(name) for name in names)
                    or len(set(names)) != len(names)):
                raise ValueError()
            return names
    except (AttributeError, OSError, TypeError, ValueError, KeyError, BadZipFile, PlyParseError) as exc:
        raise ValueError(Message("Файл признаков NPZ должен содержать features с одной строкой на вершину PLY, "
                                 "1–32 числовыми каналами и уникальными именами names, если они заданы.")) from exc


def view_positions(depth, frame):
    """Unproject camera-axis Z to 3D coordinates at the centre of each pixel."""
    focal = np.asarray(frame["camera_matrix"], dtype=np.float32)
    h, w = depth.shape
    result = np.empty((h, w, 3), dtype=np.float32)
    result[..., 0] = depth * ((np.arange(w, dtype=np.float32) - focal[0, 2]) / focal[0, 0])
    result[..., 1] = depth * ((np.arange(h, dtype=np.float32) - focal[1, 2]) / focal[1, 1])[:, None]
    result[..., 2] = depth
    return result


def _depth_normals(depth, frame):
    positions = view_positions(depth, frame)
    result = np.zeros_like(positions)
    center = depth[1:-1, 1:-1]
    tolerance = .1 * center
    neighbors = (depth[1:-1, :-2], depth[1:-1, 2:], depth[:-2, 1:-1], depth[2:, 1:-1])
    valid = center > 0
    for neighbor in neighbors:
        valid &= (neighbor > 0) & (np.abs(center - neighbor) < tolerance)
    dx = positions[1:-1, 2:] - positions[1:-1, :-2]
    dy = positions[2:, 1:-1] - positions[:-2, 1:-1]
    normal = np.cross(dy, dx)
    length = np.linalg.norm(normal, axis=-1)
    valid &= length > 1e-12
    normal /= np.maximum(length[..., None], 1e-12)
    normal[~valid] = 0.
    result[1:-1, 1:-1] = normal @ np.asarray(frame["world_to_camera"], dtype=np.float32)[:3, :3]
    return result


def depth_mask_paths(camera, indices=None):
    directory = _effective_masks(camera)
    if directory is None:
        return {}
    return {frame["plate_index"]: path for frame in camera.clip.project.tracking_frames()
            if (indices is None or frame["plate_index"] in indices)
            and (path := _mask_file(directory, frame["file_name"])) is not None}


def project_tracking_mask(optics, frame, path):
    """Transform a camera mask into the calibrated pixel coordinates of a render."""
    lens = optics._lens_at(frame["index"])
    pixels, valid = optics._project(read_gray(path), tuple(frame["size"]), lens, cv2.INTER_NEAREST)
    keep = pixels > 127
    return keep & valid if valid is not None else keep


def _depth_agreement(depth, reference):
    # Test local depth consistency in relative units so this is independent
    # of the scale of the solved scene.
    height, width = depth.shape
    padded = np.pad(depth, 1)
    tolerance = .025 * reference
    count = np.zeros(depth.shape, dtype=np.uint8)
    for y, x in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        neighbor = padded[y:y + height, x:x + width]
        count += (neighbor > 0) & (np.abs(neighbor - reference) <= tolerance)
    return count


def _filter_surface_depth(depth, alpha, valid, shot_mask):
    valid &= alpha >= SURFACE_DEPTH_ALPHA
    if shot_mask is not None:
        valid &= shot_mask
    depth[~valid] = 0.
    # Require at least two agreeing neighbors. Thin structures with coherent
    # depth retain their values, while unsupported spikes and specks are rejected.
    depth[_depth_agreement(depth, depth) < 2] = 0.
    repair = (depth == 0) & (alpha >= .75)
    if shot_mask is not None:
        repair &= shot_mask
    if repair.any():
        median = cv2.medianBlur(depth, 3)
        repair &= (median > 0) & (_depth_agreement(depth, median) >= 6)
        depth[repair] = median[repair]
    return depth > 0


def _clean_passes(arrays, frame, mask, *, depth_only, depth_filter="raw", shot_mask=None):
    alpha, depth = arrays["alpha"], arrays["depth"]
    alpha[~np.isfinite(alpha)] = 0
    np.clip(alpha, 0, 1, out=alpha)
    if mask is not None:
        alpha[~mask] = 0
    valid = ((alpha >= MIN_DEPTH_ALPHA) & np.isfinite(depth)
             & (depth > frame["near"]) & (depth < frame["far"]))
    if depth_filter == "surface":
        valid = _filter_surface_depth(depth, alpha, valid, shot_mask)
    else:
        depth[~valid] = 0
    if depth_only:
        return
    if "normal" not in arrays:
        arrays["normal"] = _depth_normals(depth, frame)
    arrays["normal"][~valid] = 0
    np.nan_to_num(arrays["normal"], copy=False, nan=0., posinf=0., neginf=0.)
    arrays["rgb"][alpha <= 0] = 0
    if "features" in arrays:
        arrays["features"][alpha <= 0] = 0
        np.nan_to_num(arrays["features"], copy=False, nan=0., posinf=0., neginf=0.)


class _RenderCancel:
    def __init__(self, parent):
        self.parent = parent
        self.failed = Event()

    def is_set(self):
        return self.failed.is_set() or (self.parent is not None and self.parent.is_set())


def _cuda_devices(python, work, cancel, progress):
    if python is None:
        return []
    worker = Path(__file__).with_name("gsplat_render.py").resolve()
    log = work / "devices.log"
    report(progress, Message("Проверка CUDA для gsplat…"))
    try:
        _run_process([str(python), "-I", "-X", "utf8", str(worker), "devices"],
                     work, log, cancel, timeout=60)
        devices = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        return [device for device in devices if type(device.get("index")) is int and device.get("name")]
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, IndexError, subprocess.TimeoutExpired):
        return []


def render_views(camera, scene, directory, *, max_side=0, max_frames=None, devices="auto", features=None,
                 progress=None, cancel=None, on_frame=None, float_rgb=False, depth_only=False,
                 depth_filter="raw", use_shot_mask=True):
    """Render registered shot frames in the same pinhole space as the plate export."""
    validate_scene(camera, scene)
    frames, masks = _prepare_views(camera, max_side, max_frames, cancel)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    features = Path(features).resolve() if features is not None else None
    source = _file_stamp(scene.path)
    names = read_feature_names(features, scene)
    feature_source = _file_stamp(features) if features is not None else None
    depth_indices = {frame["index"] for frame in frames} if depth_filter == "surface" and use_shot_mask else None
    depth_masks = depth_mask_paths(camera, depth_indices) if depth_indices is not None else {}
    mask_stamps = {index: _file_stamp(path) for index, path in depth_masks.items()}
    sidecar = splat_metadata(scene.path)
    metadata = {**sidecar, **(scene.info or {})}
    representation = "2dgs" if metadata.get("representation") == "2dgs" else "3dgs"
    normal_source = "2dgs" if representation == "2dgs" else "depth_gradient"
    token = _RenderCancel(cancel)
    rendered = 0
    progress_lock = Lock()
    with _training_workspace(directory) as work:
        python = find_gsplat_python()
        available = _cuda_devices(python, work, token, progress) if devices != "cpu" else []
        usable = available[:1] if devices == "single" else available
        usable = usable[:len(frames)]
        if not usable and representation == "2dgs":
            raise RuntimeError(Message("Для рендера проходов 2DGS нужен gsplat с CUDA."))
        backend = "gsplat" if usable else "cpu"
        if not usable:
            report(progress, Message("Рендер 3DGS на процессоре."))
        if len(usable) > 1:
            report(progress, Message("Распределение ракурсов между {0} GPU.", len(usable)))
        partitions = usable or [{"index": None}]
        count = len(partitions)

        def dispatch(slot, device):
            nonlocal rendered
            staging = work / f"device-{slot}"
            staging.mkdir()
            assigned = frames[slot::count]
            optics = clip_renderer(replace(camera.clip, camera=camera)) if depth_masks else None
            request = staging / "render.json"
            write_json(request, {
                "scene": str(scene.path.resolve()), "output": str(staging), "frames": assigned,
                "representation": representation, "device": device["index"], "float_rgb": float_rgb,
                "features": str(features) if features else None, "streaming": True, "depth_only": depth_only,
            })
            if backend == "gsplat":
                worker = Path(__file__).with_name("gsplat_render.py").resolve()
                command = [str(python), "-I", "-X", "utf8", str(worker), "passes", str(request)]
            else:
                command = [app_worker_python(), "-X", "utf8", "-m", "camtrack.splat_cpu_worker", str(request)]
            next_frame = 0

            def consume():
                nonlocal next_frame, rendered
                while next_frame < len(assigned):
                    check_cancel(token)
                    frame = assigned[next_frame]
                    index = frame["index"]
                    path = staging / f"{index}.npz"
                    if not path.is_file():
                        return
                    with np.load(path, allow_pickle=False) as result:
                        arrays = dict(result)
                    path.unlink()
                    mask_path = depth_masks.get(index)
                    shot_mask = project_tracking_mask(optics, frame, mask_path) if mask_path is not None else None
                    _clean_passes(arrays, frame, masks[frame["lens_id"]], depth_only=depth_only,
                                  depth_filter=depth_filter, shot_mask=shot_mask)
                    if on_frame is None:
                        np.savez(directory / f"{index}.npz", **arrays)
                    else:
                        on_frame(frame, arrays, names)
                    next_frame += 1
                    with progress_lock:
                        rendered += 1
                        if rendered == 1 or rendered == len(frames) or rendered % 10 == 0:
                            report(progress, Message("Рендер проходов из сплатов · {0} / {1}", rendered, len(frames)))

            _run_process(command, APP_ROOT, staging / "render.log", token, observe=consume)
            if next_frame != len(assigned):
                raise RuntimeError(Message("Рендер сплатов завершился без части кадров."))

        if count == 1:
            dispatch(0, partitions[0])
        else:
            with ThreadPoolExecutor(max_workers=count) as executor:
                futures = [executor.submit(dispatch, slot, device) for slot, device in enumerate(partitions)]
                try:
                    for future in as_completed(futures):
                        future.result()
                except BaseException:
                    token.failed.set()
                    raise

    if (_file_stamp(scene.path) != source or splat_metadata(scene.path) != sidecar
            or features is not None and _file_stamp(features) != feature_source):
        raise ValueError(Message("Сплат-сцена или признаки изменились во время рендера."))
    if depth_indices is not None:
        current_masks = depth_mask_paths(camera, depth_indices)
        if current_masks != depth_masks or any(_file_stamp(path) != mask_stamps[index]
                                               for index, path in current_masks.items()):
            raise ValueError(Message("Маски трекинга изменились во время рендера глубины."))
    return {"frames": frames, "backend": backend, "devices": usable, "representation": representation,
            "normal_source": normal_source, "feature_names": names,
            "depth_filter": depth_filter, "depth_mask": "tracking" if depth_masks else None,
            "depth_source": "median_or_expected_camera_z" if representation == "2dgs" else "expected_camera_z"}
