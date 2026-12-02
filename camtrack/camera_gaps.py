"""Recover short interior gaps without creating new camera measurements."""

from __future__ import annotations

import math

import cv2
import numpy as np


DEFAULT_MAX_POSE_GAP = 3
MAX_POSE_GAP = 12
INTERPOLATED_POSE = "interpolated"

_MIN_ANCHOR_OBSERVATIONS = 8
_MAX_ANCHOR_ROTATION = math.radians(45)
_INTERPOLATION_VERSION = 1


def _anchor_pose(frame, max_error):
    if frame.get("pose_source") == INTERPOLATED_POSE:
        return None
    observations = frame.get("observations")
    error = frame.get("p95_error_px")
    if (not isinstance(observations, (list, tuple)) or len(observations) < _MIN_ANCHOR_OBSERVATIONS
            or type(error) not in (int, float) or not 0 <= error <= max_error):
        return None
    try:
        pose = np.asarray(frame["world_from_camera"], dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], (0, 0, 0, 1)):
        return None
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0:
        return None
    return pose


def _anchor_error_limit(camera):
    if not isinstance(camera, dict) or not isinstance(camera.get("model"), str):
        return None
    dimensions = camera.get("width"), camera.get("height")
    if any(type(size) is not int or size <= 0 for size in dimensions):
        return None
    try:
        params = np.asarray(camera.get("params"), dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if params.ndim != 1 or params.size < 3 or not np.isfinite(params).all() or params[0] <= 0:
        return None
    if camera["model"] in ("PINHOLE", "OPENCV", "FULL_OPENCV") and (params.size < 4 or params[1] <= 0):
        return None
    return max(4., .002 * max(dimensions))


def _interval_timing(frames, start, end):
    rows = frames[start:end + 1]
    indices = [row.get("plate_index", row.get("index", i)) for i, row in enumerate(rows, start)]
    if any(type(index) is not int or index < 0 or index != indices[0] + i for i, index in enumerate(indices)):
        return None
    times = [row.get("time_seconds") for row in rows]
    if all(time is None for time in times):
        times = list(range(len(rows)))
    if (any(type(time) not in (int, float) or not math.isfinite(time) for time in times)
            or any(left >= right for left, right in zip(times, times[1:]))):
        return None
    duration = times[-1] - times[0]
    return [indices[0], indices[-1]], [(time - times[0]) / duration for time in times[1:-1]]


def fill_camera_gaps(solution: dict, max_gap: int = DEFAULT_MAX_POSE_GAP) -> dict:
    """Estimate missing poses between nearby measured anchors with the same lens."""
    if type(max_gap) is not int or not 0 <= max_gap <= MAX_POSE_GAP:
        raise ValueError(f"max_gap must be an integer from 0 to {MAX_POSE_GAP}")
    if max_gap == 0:
        return solution

    frames = solution["frames"]
    cameras = solution.get("cameras", {})
    recovered = {}
    previous = None
    for right, frame in enumerate(frames):
        if frame.get("world_from_camera") is None:
            continue
        left, previous = previous, right
        if left is None or not 1 <= right - left - 1 <= max_gap:
            continue
        anchor = frames[left]
        camera_id = anchor.get("camera_id")
        if camera_id is None or str(camera_id) != str(frame.get("camera_id")):
            continue
        max_error = _anchor_error_limit(cameras.get(str(camera_id)))
        if max_error is None:
            continue
        left_pose, right_pose = _anchor_pose(anchor, max_error), _anchor_pose(frame, max_error)
        timing = _interval_timing(frames, left, right)
        if left_pose is None or right_pose is None or timing is None:
            continue
        # The shortest SO(3) geodesic is equivalent to quaternion SLERP.
        turn = cv2.Rodrigues(left_pose[:3, :3].T @ right_pose[:3, :3])[0]
        if np.linalg.norm(turn) > _MAX_ANCHOR_ROTATION:
            continue
        anchors, fractions = timing
        for index, fraction in enumerate(fractions, left + 1):
            pose = np.eye(4)
            pose[:3, :3] = left_pose[:3, :3] @ cv2.Rodrigues(turn * fraction)[0]
            pose[:3, 3] = (1. - fraction) * left_pose[:3, 3] + fraction * right_pose[:3, 3]
            recovered[index] = dict(frames[index], camera_id=camera_id, world_from_camera=pose.tolist(),
                                    pose_source=INTERPOLATED_POSE, interpolation_anchors=anchors,
                                    observations=[], observation_count=0, median_error_px=None, p95_error_px=None)

    if not recovered:
        return solution
    frames = [recovered.get(index, frame) for index, frame in enumerate(frames)]
    posed = sum(frame.get("world_from_camera") is not None for frame in frames)
    interpolated = sum(frame.get("pose_source") == INTERPOLATED_POSE for frame in frames)
    summary = dict(solution.get("summary", {}), posed_frames=posed, interpolated_frames=interpolated)
    summary.setdefault("registered_frames", posed - interpolated)
    summary.setdefault("total_frames", len(frames))
    return dict(solution, frames=frames, summary=summary,
                pose_interpolation={"version": _INTERPOLATION_VERSION, "max_gap": max_gap})
