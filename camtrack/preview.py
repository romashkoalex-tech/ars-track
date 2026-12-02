"""Measure intermediate preview poses against a sparse COLMAP keyframe map."""

from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import time
from pathlib import Path

import cv2
import numpy as np

from .i18n import Message
from .job_preview import frame_preview
from .project import check_cancel, read_gray, with_observation_stats


@dataclass(frozen=True)
class PreviewQuality:
    name: str
    keyframes_per_second: int
    sift_size: int
    features: int
    flow_size: int
    overlap: int


PREVIEW_LEVELS = {
    "draft": PreviewQuality("Черновой", 3, 960, 1600, 640, 10),
    "fast": PreviewQuality("Быстрый", 5, 1280, 2400, 960, 14),
    "balanced": PreviewQuality("Сбалансированный", 8, 1600, 3600, 1120, 14),
    "detailed": PreviewQuality("Детальный", 12, 1920, 4800, 1280, 16),
    "fine": PreviewQuality("Повышенная детализация", 18, 2560, 6400, 1600, 18),
}
DEFAULT_QUALITY = "fast"
PREVIEW_SIFT_SIZE = PREVIEW_LEVELS[DEFAULT_QUALITY].sift_size
_FLOW = dict(winSize=(23, 23), maxLevel=3,
             criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 24, 0.02))


def preview_keyframes(frames: list[dict], quality: PreviewQuality = PREVIEW_LEVELS[DEFAULT_QUALITY]) -> list[int]:
    count = len(frames)
    if count < 3:
        return list(range(count))
    duration = float(frames[-1].get("time_seconds", 0)) - float(frames[0].get("time_seconds", 0))
    fps = (count - 1) / duration if math.isfinite(duration) and duration > 0 else 30.0
    # Keep enough views for initialization on short shots. Fractional strides distinguish
    # dense presets even when the target rate is close to the source frame rate.
    stride = fps / quality.keyframes_per_second
    if quality == PREVIEW_LEVELS[DEFAULT_QUALITY]:
        stride = round(stride)  # Preserve the sampling of existing fast-preview projects.
    step = max(1., min(12., stride, (count - 1) // 12))
    indices = [round(i * step) for i in range(math.ceil((count - 1) / step))]
    if indices[-1] != count - 1:
        indices.append(count - 1)
    return indices


def seed_frame_names(frames: list[dict], keys: list[int]) -> list[str]:
    """Space initialization views in clip time, keeping overlap with the target SIFT database."""
    seeds = preview_keyframes(frames, PREVIEW_LEVELS["draft"])
    # Keep the draft grid when enough of its views are present in the denser sampling.
    # For incompatible rates such as 5- and 8-frame strides, snap to the nearest target views.
    shared = set(keys).intersection(seeds)
    if len(shared) < max(3, (len(seeds) + 2) // 3):
        nearby = set()
        for seed in seeds:
            right = bisect_left(keys, seed)
            candidates = keys[max(0, right - 1):right + 1]
            nearby.add(min(candidates, key=lambda k: abs(k - seed)))
        seeds = sorted(nearby)
    return [frames[i]["file_name"] for i in seeds]


@dataclass
class Reference:
    camera_id: str
    ids: np.ndarray
    xyz: np.ndarray
    xy: np.ndarray


def _reference(frame, points, size, scale):
    if frame["world_from_camera"] is None or len(frame["observations"]) < 12:
        return None
    rows = np.asarray(frame["observations"])
    # Keep several accurate landmarks per cell, including features away from
    # the center. A dense single object should not determine the camera.
    cells = np.clip((rows[:, 1:3] / size * [8, 6]).astype(int), 0, [7, 5])
    occupied = np.zeros((6, 8), dtype=int)
    chosen = []
    for index in np.argsort(rows[:, 3], kind="stable"):
        x, y = cells[index]
        if occupied[y, x] < 12:
            chosen.append(index)
            occupied[y, x] += 1
    ids = rows[chosen, 0].astype(int)
    if len(ids) < 12:
        return None
    # COLMAP coordinates measure from pixel corners. OpenCV flow uses integer centers.
    xy = (rows[chosen, 1:3] * scale - 0.5).astype(np.float32).reshape(-1, 1, 2)
    return Reference(str(frame["camera_id"]), ids, np.asarray([points[i] for i in ids]), xy)


def _localize(ref, ref_image, target_image, mask, scale, calibration):
    xy, ok, photo = cv2.calcOpticalFlowPyrLK(ref_image, target_image, ref.xy, None, **_FLOW)
    if xy is None:
        return None
    reverse, back_ok, _ = cv2.calcOpticalFlowPyrLK(target_image, ref_image, xy, None, **_FLOW)
    if reverse is None:
        return None
    uv = (xy[:, 0].astype(float) + 0.5) / scale
    height, width = target_image.shape
    good = (ok.ravel().astype(bool) & back_ok.ravel().astype(bool) & (photo.ravel() < 22)
            & (np.linalg.norm(reverse[:, 0] - ref.xy[:, 0], axis=1) < 0.75)
            & (xy[:, 0, 0] >= 0) & (xy[:, 0, 0] < width - 1)
            & (xy[:, 0, 1] >= 0) & (xy[:, 0, 1] < height - 1))
    keep = np.flatnonzero(good)
    if mask is not None and keep.size:
        pixels = np.floor(uv[keep]).astype(int)
        keep = keep[mask[pixels[:, 1], pixels[:, 0]] != 0]
    if len(keep) < 12:
        return None
    xyz, uv, ids = ref.xyz[keep], uv[keep], ref.ids[keep]
    intrinsic, distortion = calibration
    tolerance = max(2.0, 1.35 / min(scale))
    minimum = max(12, math.ceil(0.45 * len(ids)))
    try:
        success, rv, tv, inliers = cv2.solvePnPRansac(
            xyz, uv, intrinsic, distortion, iterationsCount=100, reprojectionError=tolerance,
            confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
        )
        if not success or inliers is None or len(inliers) < minimum:
            return None
        selected = inliers.ravel()
        rv, tv = cv2.solvePnPRefineLM(xyz[selected], uv[selected], intrinsic, distortion, rv, tv)
    except cv2.error:
        return None
    rotation, _ = cv2.Rodrigues(rv)
    projected, _ = cv2.projectPoints(xyz, rv, tv, intrinsic, distortion)
    errors = np.linalg.norm(projected[:, 0] - uv, axis=1)
    valid = (errors <= tolerance) & ((xyz @ rotation[2] + tv[2, 0]) > 0)
    if valid.sum() < minimum:
        return None
    cells = (uv[valid] * scale / [width, height] * [4, 3]).astype(int)
    if np.unique(cells[:, 0] + 4 * cells[:, 1]).size < 4:
        return None
    pose = np.eye(4)
    pose[:3, :3] = rotation.T
    pose[:3, 3] = -rotation.T @ tv.ravel()
    residuals = errors[valid]
    observations = [[int(i), float(x), float(y), float(e)]
                    for i, (x, y), e in zip(ids[valid], uv[valid], residuals)]
    median, p95 = np.percentile(residuals, [50, 95])
    return dict(camera_id=ref.camera_id, world_from_camera=pose.tolist(), observations=observations,
                observation_count=len(observations), median_error_px=float(median),
                p95_error_px=float(p95), pose_source="optical_flow_pnp")


def track_intermediate_frames(solution, keys, directory: Path, masks, calibrations, progress, cancel,
                              quality: PreviewQuality = PREVIEW_LEVELS[DEFAULT_QUALITY], *, live=None):
    frames = solution["frames"]
    size = np.asarray(solution["image_size"])
    proxy_size = np.maximum(1, np.rint(size * min(1.0, quality.flow_size / max(size))).astype(int))
    scale = proxy_size / size
    points = {p["id"]: p["xyz"] for p in solution["points"]}
    refs = {i: _reference(frames[i], points, size, scale) for i in keys}
    for i in keys:
        if frames[i]["world_from_camera"] is not None:
            frames[i]["pose_source"] = "colmap"

    def load_image(i):
        check_cancel(cancel)
        name = frames[i]["file_name"]
        image = read_gray(directory / name)
        if image.shape != tuple(size[::-1]):
            raise RuntimeError(Message("Размер кадра {0} отличается от размера шота.", name))
        return cv2.resize(image, tuple(proxy_size), interpolation=cv2.INTER_AREA)

    def solve_interval(bounds):
        start, end = bounds
        results = []
        anchors = {k: load_image(k) for k in (start, end) if refs[k] is not None}
        for i in range(start + 1, end):
            check_cancel(cancel)
            if not anchors:
                break
            target = load_image(i)
            mask = read_gray(masks / (frames[i]["file_name"] + ".png")) if masks is not None else None
            for k in sorted(anchors, key=lambda k: abs(k - i)):
                result = _localize(refs[k], anchors[k], target, mask, scale, calibrations[refs[k].camera_id])
                if result is not None:
                    results.append((i, result))
                    break
        return results

    intervals = [(a, b) for a, b in zip(keys, keys[1:]) if b > a + 1]
    tracked = 0
    next_preview = 0.
    if intervals:
        progress(Message("Измеряю промежуточные позы по оптическому потоку и 3D-точкам."))
        with ThreadPoolExecutor(max_workers=min(4, len(intervals))) as pool:
            for n, results in enumerate(pool.map(solve_interval, intervals), 1):
                check_cancel(cancel)
                for i, result in results:
                    frames[i].update(result)
                if live and results and time.monotonic() >= next_preview:
                    live(frame_preview(frames[results[-1][0]], Message("Превью · поза по оптическому потоку")))
                    next_preview = time.monotonic() + .24
                tracked += len(results)
                if n % 5 == 0 or n == len(intervals):
                    progress(Message("Превью · обработано интервалов {0}/{1}", n, len(intervals)))
    measured = sum(f["world_from_camera"] is not None for f in frames)
    result = with_observation_stats(solution, frames)
    result["summary"].update(registered_frames=measured, keyframes=len(keys),
                             registered_keyframes=measured - tracked, flow_frames=tracked)
    return result
