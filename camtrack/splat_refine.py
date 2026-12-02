"""Refine camera poses using RGB and depth rendered from a fixed Gaussian scene."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
import time

import cv2
import numpy as np

from . import splats
from .gsplat_render import splat_metadata
from .i18n import Message
from .job_preview import frame_preview
from .local_tools import ROOT, app_worker_python, find_runtime_python
from .project import with_observation_stats
from .splats import (
    _check_cancel,
    _cv_camera,
    _mask_file,
    _prepare_image,
    _read_image,
    _rectifier,
    _report,
    _run_process,
)


def find_splat_renderer(root: Path | None = None) -> Path | None:
    """Find the optional, isolated Python environment containing Open3D."""
    override = os.environ.get("CAMTRACK_SPLAT_PYTHON")
    if override and (python := Path(override).expanduser()).is_file():
        return python.absolute()
    bases = [Path(root)] if root is not None else [
        Path(__file__).resolve().parents[1], Path(sys.executable).resolve().parent
    ]
    for base in bases:
        if python := find_runtime_python("renderer", root=base, venv="splat-venv", packages=("open3d",)):
            return python
    return None


def _control_tracks(frame: dict, point_by_id: dict, camera: dict, matrix: np.ndarray,
                    valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    observations = [
        row for row in frame.get("observations", ())
        if int(row[0]) in point_by_id and np.isfinite(row[1:]).all()
    ]
    # Selection is fixed before pose optimization. The matcher cannot use these neighborhoods.
    if len(observations) < 15:
        return None
    matrix_raw, distortion, fisheye = _cv_camera(camera)
    original = np.array([row[1:3] for row in observations]) - .5
    data = original.reshape(-1, 1, 2)
    if fisheye:
        rectified = cv2.fisheye.undistortPoints(data, matrix_raw, distortion, P=matrix)
    else:
        rectified = cv2.undistortPoints(data, matrix_raw, distortion, P=matrix)
    rectified = rectified.reshape(-1, 2)
    height, width = valid.shape
    cells: dict[tuple[int, int], tuple[float, int]] = {}
    for index, (x, y) in enumerate(rectified):
        if not (8 <= x < width - 8 and 8 <= y < height - 8 and valid[round(y), round(x)]):
            continue
        grid_x, grid_y = 8 * x / width, 6 * y / height
        cell = (int(grid_x), int(grid_y))
        distance = (grid_x - cell[0] - .5) ** 2 + (grid_y - cell[1] - .5) ** 2
        choice = (distance, index)
        if cell not in cells or choice < cells[cell]:
            cells[cell] = choice
    selected = [index for _, index in cells.values()]
    if len(selected) < 10:
        return None
    coords = np.asarray([point_by_id[int(observations[i][0])] for i in selected], dtype=np.float64)
    return coords, original[selected], rectified[selected]


def _subpixel_matches(rendered, source, starts, ends, source_mask):
    """Refine descriptor matches against the rasterized plate and reject unstable patches."""
    # SIFT initializes the displacement; optical flow only refines the local patch.
    origin = np.asarray(starts, dtype=np.float32).reshape(-1, 1, 2)
    target = np.asarray(ends, dtype=np.float32).reshape(-1, 1, 2)
    options = {
        "winSize": (15, 15), "maxLevel": 1,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01),
        "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
    }
    refined, forward, residual = cv2.calcOpticalFlowPyrLK(rendered, source, origin, target.copy(), **options)
    reliable = forward.ravel().astype(bool) & (residual.ravel() < 24.)
    reliable &= np.linalg.norm(refined - target, axis=-1).ravel() < 3.5
    xy = refined.reshape(-1, 2)
    height, width = source_mask.shape
    reliable &= (xy[:, 0] >= 0) & (xy[:, 0] < width - .5) & (xy[:, 1] >= 0) & (xy[:, 1] < height - .5)
    indices = np.flatnonzero(reliable)
    x, y = np.rint(xy[indices]).astype(int).T
    indices = indices[source_mask[y, x] != 0]
    if not len(indices):
        return indices, xy[indices]
    start = origin[indices]
    roundtrip, backward, _ = cv2.calcOpticalFlowPyrLK(source, rendered, refined[indices], start.copy(), **options)
    consistent = np.linalg.norm(roundtrip - start, axis=-1).ravel() < .65
    indices = indices[backward.ravel().astype(bool) & consistent]
    return indices, xy[indices]


def _matches_for_pose(rgb: np.ndarray, depth: np.ndarray, source: np.ndarray, valid: np.ndarray,
                      heldout_image_points: np.ndarray, matrix: np.ndarray, pose: np.ndarray,
                      depth_range: tuple[float, float], detector, matcher):
    near, far = depth_range
    depth_mask = np.isfinite(depth) & (depth > near) & (depth < .99 * far)
    rendered_mask = cv2.erode((depth_mask * 255).astype(np.uint8), np.ones((5, 5), dtype=np.uint8))
    source_mask = (valid * 255).astype(np.uint8)
    for xy in heldout_image_points:
        cv2.circle(source_mask, tuple(np.rint(xy).astype(int)), 9, 0, -1)

    rendered = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2GRAY)
    source_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    a, da = detector.detectAndCompute(rendered, rendered_mask)
    b, db = detector.detectAndCompute(source_gray, source_mask)
    if da is None or db is None or min(len(da), len(db)) < 15:
        return None
    ab = matcher.knnMatch(da, db, k=2)
    ba = {match.queryIdx: match.trainIdx for match in matcher.match(db, da)}
    object_points, image_points, render_points = [], [], []
    inverse = np.linalg.inv(matrix)
    cutoff = max(14, max(depth.shape) * .045)
    for pair in ab:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance >= .78 * second.distance or ba.get(first.trainIdx) != first.queryIdx:
            continue
        start, end = a[first.queryIdx].pt, b[first.trainIdx].pt
        if np.linalg.norm(np.subtract(start, end)) > cutoff:
            continue
        x, y = np.rint(start).astype(int)
        values = depth[y - 1:y + 2, x - 1:x + 2]
        if values.shape != (3, 3) or not np.isfinite(values).all():
            continue
        distance = float(np.median(values))
        if not near < distance < .99 * far or np.ptp(values) > .08 * distance:
            continue
        ray = inverse @ [*start, 1.0]
        object_points.append(pose[:3, :3] @ (ray * distance) + pose[:3, 3])
        image_points.append(end)
        render_points.append(start)
    if len(object_points) < 12:
        return None
    xyz = np.asarray(object_points)
    indices, refined = _subpixel_matches(rendered, source_gray, render_points, image_points, source_mask)
    if len(indices) >= 12 and len(indices) >= .45 * len(xyz):
        return (xyz[indices], np.asarray(refined, dtype=np.float64)), "rgb_subpixel"
    return (xyz, np.asarray(image_points)), "sift"


def _fit_pose(matches, matrix: np.ndarray, previous: np.ndarray, image_shape: tuple[int, int],
              depth: float) -> tuple[np.ndarray | None, int]:
    if matches is None:
        return None, 0
    xyz, image = matches
    initial = np.linalg.inv(previous)
    rotation = cv2.Rodrigues(initial[:3, :3])[0]
    translation = initial[:3, 3].reshape(3, 1).copy()
    try:
        ok, rotation, translation, inliers = cv2.solvePnPRansac(
            xyz, image, matrix, None, rotation, translation, True,
            iterationsCount=320, reprojectionError=2.25, confidence=.995,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        count = 0 if inliers is None else len(inliers)
        if not ok or count < 12 or count < .35 * len(xyz):
            return None, count
        indices = inliers.ravel()
        height, width = image_shape
        coverage = np.ptp(image[indices], axis=0) / [width, height]
        if min(coverage) < .19:
            return None, count
        rotation, translation = cv2.solvePnPRefineLM(
            xyz[indices], image[indices], matrix, None, rotation, translation
        )
    except cv2.error:
        return None, 0
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = cv2.Rodrigues(rotation)[0]
    world_to_camera[:3, 3] = translation.ravel()
    refined = np.linalg.inv(world_to_camera)
    relative = refined[:3, :3] @ previous[:3, :3].T
    rotation_change = np.degrees(np.linalg.norm(cv2.Rodrigues(relative)[0]))
    translation_change = np.linalg.norm(refined[:3, 3] - previous[:3, 3])
    if rotation_change > 4 or translation_change > .04 * depth:
        return None, count
    return refined, count


def _reprojection_errors(points: np.ndarray, image: np.ndarray,
                         pose: np.ndarray, camera: dict) -> np.ndarray:
    matrix, distortion, fisheye = _cv_camera(camera)
    transform = np.linalg.inv(pose)
    rotation = cv2.Rodrigues(transform[:3, :3])[0]
    translation = transform[:3, 3].copy()
    xyz = np.ascontiguousarray(points.reshape(-1, 1, 3), dtype=np.float64)
    project = cv2.fisheye.projectPoints if fisheye else cv2.projectPoints
    coords = project(xyz, rotation, translation, matrix, distortion)[0].reshape(-1, 2)
    error = np.linalg.norm(coords - image, axis=1)
    camera_z = points @ transform[2, :3] + transform[2, 3]
    error[(camera_z <= 0) | ~np.isfinite(error)] = np.inf
    return error


def _render_frames(reference: Path, frames: list[dict], source: Path, cameras: dict, work: Path,
                   max_side: int, points: np.ndarray, progress, cancel, *,
                   gsplat_python: Path | None, representation: str) -> tuple[dict[int, tuple], str | None, Path]:
    manifest, jobs = [], {}
    cached = {}
    for frame in frames:
        _check_cancel(cancel)
        file_name = frame["file_name"]
        if Path(file_name).name != file_name:
            raise RuntimeError(Message("Недопустимое имя кадра: {0}", file_name))
        camera_id = str(frame["camera_id"])
        camera = cameras[camera_id]
        image = _read_image(source / file_name, cv2.IMREAD_COLOR)
        source_size = tuple(image.shape[1::-1])
        key = (camera_id, source_size)
        if key not in cached:
            cached[key] = _rectifier(camera, max_side, source_size)
        shape, _, matrix_corner, _, _ = cached[key]
        pose = np.asarray(frame["world_from_camera"], dtype=np.float64)
        transform = np.linalg.inv(pose)
        view_z = points @ transform[2, :3] + transform[2, 3]
        positive = view_z[view_z > 1e-10]
        if len(positive) < 8:
            continue
        near = max(float(np.percentile(positive, 1)) * .015, 1e-9)
        far = max(float(np.percentile(positive, 99)) * 3, near * 10)
        index = frame["index"]
        manifest.append({
            "index": index, "size": shape, "camera_matrix": matrix_corner.tolist(),
            "world_to_camera": transform.tolist(), "near": near, "far": far,
        })
        jobs[index] = (cached[key], near, far, float(np.median(positive)))
    if not manifest:
        return {}, None, work
    manifest_path = work / "render.json"
    request = {"scene": str(reference), "frames": manifest, "representation": representation}
    if gsplat_python is not None:
        manifest_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        worker = Path(__file__).with_name("gsplat_render.py").resolve()
        try:
            _run_process([str(gsplat_python), "-I", "-X", "utf8", str(worker), "batch", str(manifest_path)],
                         work, work / "gsplat-render.log", cancel, progress)
        except InterruptedError:
            raise
        except (OSError, RuntimeError) as exc:
            if representation == "2dgs":
                raise RuntimeError(Message("Не удалось отрендерить сплат-сцену в gsplat. {0}", exc)) from exc
        else:
            return jobs, "gsplat", work

    _report(progress, Message("Рендер 3DGS на процессоре."))
    output = work / "cpu"
    output.mkdir()
    for frame in manifest:
        frame["raster_matrix"] = frame["camera_matrix"]
    request.update(output=str(output), float_rgb=False, features=None)
    manifest_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
    completed = 0

    def observe():
        nonlocal completed
        previous = completed
        while completed < len(manifest) and (output / f"{manifest[completed]['index']}.npz").is_file():
            completed += 1
        if completed != previous and (previous == 0 or completed == len(manifest) or completed // 10 > previous // 10):
            _report(progress, Message("Рендеринг опорных изображений · {0} / {1}", completed, len(manifest)))

    try:
        _run_process([app_worker_python(), "-X", "utf8", "-m", "camtrack.splat_cpu_worker", str(manifest_path)],
                     ROOT, work / "cpu-render.log", cancel, observe=observe)
    except InterruptedError:
        raise
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(Message("Не удалось отрендерить сплат-сцену на процессоре. {0}", exc)) from exc
    if completed != len(manifest):
        raise RuntimeError(Message("Рендер сплатов завершился без части кадров."))
    return jobs, "cpu", output


def _evaluate_frame(frame, camera, point_by_id, job, render_path, frames_dir, masks_dir, detector, matcher):
    map_data, near, far, depth = job
    _, matrix, _, _, _ = map_data
    source, mask = _prepare_image(
        frames_dir / frame["file_name"], map_data, _mask_file(masks_dir, frame["file_name"])
    )
    controls = _control_tracks(frame, point_by_id, camera, matrix, mask)
    record = {"frame": frame["index"], "status": "insufficient_controls"}
    if controls is None:
        return frame, record
    control_xyz, control_xy, control_undistorted = controls
    initial = np.asarray(frame["world_from_camera"], dtype=np.float64)
    before = _reprojection_errors(control_xyz, control_xy, initial, camera)
    finite = np.isfinite(before)
    record["control_count"] = int(finite.sum())
    if finite.sum() < 10:
        record["status"] = "control_projection_invalid"
        return frame, record
    old_median, old_p95 = np.percentile(before[finite], [50, 95])
    old_max = float(np.max(before[finite]))
    record.update(
        median_before_px=float(old_median),
        p95_before_px=float(old_p95),
        max_before_px=old_max,
    )
    with np.load(render_path) as render:
        rgb = render["rgb"]
        if "alpha" in render:
            # Match the premultiplied RGB delivered by the gsplat batch renderer.
            rgb = np.rint(rgb * render["alpha"][..., None]).astype(np.uint8)
        result = _matches_for_pose(
            rgb, render["depth"], source, mask, control_undistorted, matrix, initial,
            (near, far), detector, matcher,
        )
    matches = None
    if result is not None:
        matches, method = result
        record.update(splat_matches=len(matches[0]), matching=method)
    candidate, inliers = _fit_pose(matches, matrix, initial, mask.shape, depth)
    record["splat_inliers"] = inliers
    if candidate is None:
        record["status"] = "no_stable_candidate"
        return frame, record

    after = _reprojection_errors(control_xyz, control_xy, candidate, camera)
    if not np.isfinite(after[finite]).all():
        record["status"] = "control_projection_invalid"
        return frame, record
    new_median, new_p95 = np.percentile(after[finite], [50, 95])
    new_max = float(np.max(after[finite]))
    record.update(
        status="rejected_by_control",
        median_candidate_px=float(new_median),
        p95_candidate_px=float(new_p95),
        max_candidate_px=new_max,
    )
    if (new_median >= old_median - max(.03, old_median * .02)
            or new_p95 > old_p95 + .03
            or new_max > old_max + .05):
        return frame, record

    observations = frame.get("observations", [])
    indices = [index for index, row in enumerate(observations) if int(row[0]) in point_by_id]
    xyz = np.asarray([point_by_id[int(observations[index][0])] for index in indices])
    xy = np.asarray([observations[index][1:3] for index in indices]) - .5
    errors = _reprojection_errors(xyz, xy, candidate, camera)
    if not np.isfinite(errors).all():
        record["status"] = "projection_invalid"
        return frame, record
    baseline = _reprojection_errors(xyz, xy, initial, camera)
    median, p95 = np.percentile(errors, [50, 95])
    baseline_median, baseline_p95 = np.percentile(baseline[np.isfinite(baseline)], [50, 95])
    record.update(
        full_median_before_px=float(baseline_median), full_median_candidate_px=float(median),
        full_p95_before_px=float(baseline_p95), full_p95_candidate_px=float(p95),
    )
    if median > baseline_median + 1e-4 or p95 > baseline_p95 + 1e-4:
        record["status"] = "rejected_by_full_tracks"
        return frame, record
    updated = [list(row) for row in observations]
    for index, error in zip(indices, errors):
        updated[index][3] = float(error)
    record["status"] = "accepted"
    return dict(
        frame, world_from_camera=candidate.tolist(), observations=updated,
        median_error_px=float(median), p95_error_px=float(p95),
    ), record


def _shot_reprojection_worsened(original: dict, refined: dict) -> bool:
    for metric in ("median_error_px", "p95_error_px"):
        before = original.get("summary", {}).get(metric)
        after = refined.get("summary", {}).get(metric)
        if before is not None and after is not None and after > before + 1e-4:
            return True
    return False


def refine_splats(
    solution: dict,
    frames_dir: Path,
    ply: Path,
    *,
    masks_dir: Path | None = None,
    representation: str | None = None,
    max_side: int = 720,
    progress=None,
    cancel=None,
    live=None,
) -> dict:
    """Return a new solve with only independently validated pose changes."""
    _check_cancel(cancel)
    ply = Path(ply).resolve()
    if not ply.is_file():
        raise RuntimeError(Message("Файл сплат-сцены не найден: {0}", ply))
    representation = representation or splat_metadata(ply).get("representation", "3dgs")
    gsplat_python = splats.find_gsplat_python()
    if representation == "2dgs" and gsplat_python is None:
        raise RuntimeError(Message("Для gsplat нужна доступная видеокарта NVIDIA с CUDA."))
    frames_dir = Path(frames_dir).resolve()
    masks_dir = Path(masks_dir) if masks_dir is not None else None
    cameras = solution["cameras"]
    points = {int(p["id"]): p["xyz"] for p in solution.get("points", ()) if np.isfinite(p["xyz"]).all()}
    eligible = [
        f for f in solution["frames"] if f.get("world_from_camera") is not None
        and f.get("camera_id") is not None and len(f.get("observations", ())) >= 15
    ]
    if not points or not eligible:
        raise RuntimeError(Message("Недостаточно контрольных треков для проверки поправок по сплатам."))
    detector = cv2.SIFT_create(nfeatures=1800, contrastThreshold=.012)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    by_index, report = {}, []
    with tempfile.TemporaryDirectory(prefix="camtrack-splats-") as temporary:
        work = Path(temporary)
        _report(progress, Message("Рендеринг опорных изображений для {0} кадров", len(eligible)))
        jobs, render_backend, render_output = _render_frames(
            ply, eligible, frames_dir, cameras, work, max_side, np.asarray(list(points.values())),
            progress, cancel, gsplat_python=gsplat_python, representation=representation,
        )
        next_preview = 0.
        for row, frame in enumerate(eligible, 1):
            _check_cancel(cancel)
            index = frame["index"]
            if index not in jobs:
                report.append({"frame": index, "status": "no_depth_range"})
                continue
            by_index[index], detail = _evaluate_frame(
                frame, cameras[str(frame["camera_id"])], points, jobs[index], render_output / f"{index}.npz",
                frames_dir, masks_dir, detector, matcher,
            )
            report.append(detail)
            if live and time.monotonic() >= next_preview:
                live(frame_preview(by_index[index], Message("Уточнение по сплатам · контрольные точки")))
                next_preview = time.monotonic() + .28
            if row == 1 or row == len(eligible) or row % 10 == 0:
                _report(progress, Message("Проверка контрольных точек: {0} / {1}", row, len(eligible)))
    accepted = sum(detail["status"] == "accepted" for detail in report)
    refined = dict(solution)
    if accepted:
        frames = [by_index.get(f["index"], f) for f in solution["frames"]]
        refined = with_observation_stats(solution, frames)
        if _shot_reprojection_worsened(solution, refined):
            for detail in report:
                if detail["status"] == "accepted":
                    detail["status"] = "rejected_by_shot_summary"
            accepted = 0
            refined = dict(solution)
    summary = {
        "method": "fixed_gaussian_map_rendered_rgb_depth_pnp",
        "matching": "sift_seeded_subpixel_rgb_flow",
        "renderer": render_backend,
        "representation": representation,
        "accepted_frames": accepted,
        "evaluated_frames": len(report),
        "skipped_frames": len(solution["frames"]) - len(report),
        "frames": report,
    }
    for name, result in (("before", solution), ("after", refined)):
        summary[f"reprojection_{name}_px"] = {
            label: result.get("summary", {}).get(metric)
            for label, metric in (("median", "median_error_px"), ("p95", "p95_error_px"))
        }
    scored = [row for row in report if "max_before_px" in row]
    if scored:
        summary["max_control_before_px"] = max(row["max_before_px"] for row in scored)
        summary["max_control_after_px"] = max(
            row["max_candidate_px"] if row["status"] == "accepted" else row["max_before_px"]
            for row in scored
        )
    refined["splat_refinement"] = summary
    _report(progress, Message("Уточнение по сплатам: принято поправок {0} из {1}", accepted, len(report)))
    before, after = summary["reprojection_before_px"], summary["reprojection_after_px"]
    metrics = before["median"], after["median"], before["p95"], after["p95"]
    if None not in metrics:
        _report(progress, Message("Репроекция · медиана {0:.3f} → {1:.3f} px · P95 {2:.3f} → {3:.3f} px", *metrics))
    return refined
