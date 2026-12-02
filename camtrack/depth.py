"""Estimate temporal depth from the plate and export it in the solved camera's image space."""

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import OpenEXR

from .i18n import Message
from .local_tools import ROOT, find_pass_python
from .project import check_cancel, write_json
from .splats import _run_process


MODEL = "Video Depth Anything Small"
CHECKPOINT = "video_depth_anything_vits.pth"
PREVIEW_FRAMES = 32


def video_depth_runtime():
    runtime = ROOT / ".runtime"
    python = find_pass_python(ROOT, packages=("torch", "einops", "easydict"))
    checkpoint = runtime / "models" / CHECKPOINT
    source = runtime / "video-depth"
    if python and checkpoint.is_file() and (source / "video_depth_anything/video_depth.py").is_file():
        return python, checkpoint, source
    return None


@dataclass(frozen=True)
class DepthScale:
    slope: float
    offset: float
    near: float
    far: float
    units: str
    fit: dict | None = None

    def linear_depth(self, disparity):
        inverse = disparity * self.slope + self.offset
        return np.reciprocal(np.clip(inverse, 1. / self.far, 1. / self.near))


def _depth_samples(disparities):
    stride = max(1, len(disparities) // 32)
    sample = disparities[::stride, ::8, ::8]
    return sample[np.isfinite(sample)]


def _relative_scale(sample):
    reference = max(float(np.percentile(sample, 98)), 1e-6)
    return DepthScale(1. / reference, 0., .05, 128., "relative")


def _fit_scene_scale(scores, depths, metric):
    if len(depths) < 48:
        return None
    pairs = np.random.default_rng(0).integers(len(depths), size=(128, 2))
    target = 1. / depths
    best = np.zeros(len(depths), dtype=bool)
    for left, right in pairs:
        spread = scores[right] - scores[left]
        if abs(spread) < 1e-6:
            continue
        slope = (target[right] - target[left]) / spread
        if slope <= 0:
            continue
        shift = target[left] - slope * scores[left]
        valid = np.abs((slope * scores + shift) * depths - 1) <= .25
        if valid.sum() > best.sum():
            best = valid
    if best.mean() < .65:
        return None
    near, far = np.percentile(depths[best], (5, 95))
    if far < near * 1.35:
        return None
    design = np.column_stack((scores, np.ones(len(scores)))) * depths[:, None]
    slope, offset = np.linalg.lstsq(design[best], np.ones(int(best.sum())), rcond=None)[0]
    error = np.abs(design @ (slope, offset) - 1)
    fraction, median = float(np.mean(error <= .25)), float(np.median(error))
    if slope <= 0 or fraction < .65 or median > .15:
        return None
    return DepthScale(float(slope), float(offset), float(near / 4), float(far * 4),
                      "meters" if metric else "tracking_units",
                      {"samples": len(depths), "inlier_fraction": fraction, "median_inverse_error": median})


def _scene_scale(disparities, frames, points, size, metric, factor=1.):
    positions = {int(p["id"]): p["xyz"] for p in points}
    if not positions:
        return None
    width, height = size
    field_height, field_width = disparities.shape[1:]
    scores, depths = [], []
    for index in np.unique(np.linspace(0, len(frames) - 1, min(24, len(frames)), dtype=int)):
        frame = frames[index]
        pose = frame.get("world_from_camera")
        if pose is None:
            continue
        observations = [(positions[ident], x, y) for ident, x, y, error in frame.get("observations", ())
                        if ident in positions and error is not None and error <= 2.5
                        and 0 <= x < width and 0 <= y < height]
        if not observations:
            continue
        stride = max(1, (len(observations) + 299) // 300)
        xyz, xs, ys = zip(*observations[::stride])
        transform = np.asarray(pose, dtype=np.float64)
        z = (np.asarray(xyz) - transform[:3, 3]) @ transform[:3, 2]
        x = np.floor(np.asarray(xs) * (field_width / width)).astype(int)
        y = np.floor(np.asarray(ys) * (field_height / height)).astype(int)
        samples = disparities[index, y, x]
        valid = np.isfinite(z) & (z > 1e-8) & np.isfinite(samples) & (samples > 0)
        scores.extend(samples[valid])
        depths.extend(z[valid] * factor)
    return _fit_scene_scale(np.asarray(scores, dtype=np.float64), np.asarray(depths, dtype=np.float64), metric)


def _infer(work, frames_dir, frames, size, fps, progress, cancel):
    runtime = video_depth_runtime()
    if runtime is None:
        raise RuntimeError(Message("Для глубины по видео запустите Setup-Passes.ps1 -Depth."))
    python, checkpoint, source = runtime
    check_cancel(cancel)
    work.mkdir()
    manifest = work / "depth.json"
    write_json(manifest, {"frames": [str(frames_dir / frame["file_name"]) for frame in frames],
                         "size": list(size), "fps": float(Fraction(fps)),
                         "checkpoint": str(checkpoint), "source": str(source)})
    worker = Path(__file__).with_name("video_depth_worker.py")
    if progress:
        progress(Message("Расчёт глубины по видео · {0}", MODEL))
    _run_process([str(python), "-X", "utf8", str(worker), str(manifest)], work, work / "depth.log", cancel, progress)
    check_cancel(cancel)
    fields = np.load(work / "disparities.npy", allow_pickle=False)
    if fields.ndim != 3 or len(fields) != len(frames) or not _depth_samples(fields).size:
        raise RuntimeError(Message("Модель вернула неполную последовательность глубины."))
    details = json.loads((work / "inference.json").read_text(encoding="utf-8"))
    return fields, details


def _project(field, lens, size, cache):
    if lens is None or not lens.needs_remap:
        disparity = cv2.resize(field, size, interpolation=cv2.INTER_LINEAR)
        return disparity, np.isfinite(disparity)
    key = (id(lens), size, field.shape)
    if key not in cache:
        x, y = lens.undistort_map()
        if size != (lens.width, lens.height):
            x = cv2.resize(x, size, interpolation=cv2.INTER_LINEAR)
            y = cv2.resize(y, size, interpolation=cv2.INTER_LINEAR)
        valid = (x >= -.5) & (x < lens.width - .5) & (y >= -.5) & (y < lens.height - .5)
        x = (x + .5) * (field.shape[1] / lens.width) - .5
        y = (y + .5) * (field.shape[0] / lens.height) - .5
        cache[key] = x, y, valid
    x, y, valid = cache[key]
    disparity = cv2.remap(field, x, y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return disparity, valid & np.isfinite(disparity)


def write_depth(directory, work, frames_dir, frames, lenses, size, *, fps,
                points=(), metric=False, progress=None, cancel=None):
    fields, details = _infer(work, frames_dir, frames, size, fps, progress, cancel)
    scale = _scene_scale(fields, frames, points, size, metric) or _relative_scale(_depth_samples(fields))
    directory.mkdir()
    cache = {}
    uncalibrated = []
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    for row, (frame, field) in enumerate(zip(frames, fields), 1):
        check_cancel(cancel)
        index = frame.get("plate_index", frame["index"])
        lens = lenses.get(frame.get("render_camera_id"))
        if lens is None:
            uncalibrated.append(index)
            depth = np.zeros(size[::-1], dtype=np.float32)
            coverage = np.zeros(size[::-1], dtype=np.float16)
        else:
            disparity, valid = _project(field, lens, size, cache)
            depth = np.where(valid, scale.linear_depth(disparity), 0).astype(np.float32)
            coverage = valid.astype(np.float16)
        with OpenEXR.File(header, {"Z": depth, "coverage": coverage}) as image:
            image.write(str(directory / f"{index:06d}.exr"))
        if progress and (row == 1 or row == len(frames) or row % 10 == 0):
            progress(Message("Запись Z-depth · {0} / {1}", row, len(frames)))
    check_cancel(cancel)
    return {"engine": MODEL, "method": "temporal_video_estimate", "space": "undistorted",
            "inference": details, "units": scale.units, "scene_fit": scale.fit, "limits": [scale.near, scale.far],
            "sequence": "depth/{plate_index:06d}.exr",
            "channels": {"Z": "FLOAT estimated camera-axis depth; 0 = invalid",
                         "coverage": "HALF valid plate pixels; 0 or 1"},
            "uncalibrated_plate_indices": uncalibrated}


def depth_preview(frames_dir, frames, index, camera, size, *, fps, points=(), meter_scale=None, progress=None, cancel=None):
    from .exporter import _lens

    lens = _lens(camera) if camera is not None else None
    with TemporaryDirectory(prefix="ars-depth-preview-") as directory:
        fields, _ = _infer(Path(directory) / "render", frames_dir, frames, size, fps, progress, cancel)
    sample = _depth_samples(fields)
    scale = _scene_scale(fields, frames, points, size, meter_scale is not None, meter_scale or 1.) or _relative_scale(sample)
    factor = min(1., 1280 / max(size))
    target = tuple(max(1, round(edge * factor)) for edge in size)
    disparity, valid = _project(fields[index], lens, target, {})
    low, high = np.percentile(sample, (2, 98))
    normalized = np.clip((disparity - low) / max(high - low, 1e-6), 0, 1)
    png_array = np.where(valid, np.rint(normalized * 255), 0).astype(np.uint8)
    ok, png = cv2.imencode(".png", png_array)
    if not ok:
        raise RuntimeError(Message("Не удалось создать превью Z-depth."))
    near, far = scale.linear_depth(np.asarray([high, low]))
    return png.tobytes(), float(near), float(far), scale.units
