"""Repair a verified pose discontinuity after recovery of a camera solve."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera_gaps import INTERPOLATED_POSE
from .i18n import Message
from .preview import _FLOW, _localize, _reference
from .project import check_cancel, read_gray, report, with_observation_stats
from .solver import _projection_calibration, project_points


_WINDOW_RADIUS = 25
_MAX_SEAMS = 3
_MAX_POINTS = 1800
_MAX_EXTERNAL_OBSERVATIONS = 120
_MAX_FRAME_OBSERVATIONS = 750


def _angle(first, second):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(first.T @ second)[0])))


def _candidate_seams(frames, poses, recovered, already_repaired):
    steps = {}
    for i, (first, second) in enumerate(zip(poses, poses[1:])):
        if first is not None and second is not None and frames[i]["camera_id"] == frames[i + 1]["camera_id"]:
            steps[i] = _angle(first[:3, :3], second[:3, :3])
    candidates = []
    for i, step in steps.items():
        if step < 3.0 or i in already_repaired or recovered and not ({i, i + 1} & recovered):
            continue
        before = [steps[j] for j in range(i - 6, i) if j in steps]
        after = [steps[j] for j in range(i + 1, i + 7) if j in steps]
        if len(before) < 3 or len(after) < 3:
            continue
        neighbors = np.asarray(before + after)
        typical = float(np.median(neighbors))
        if step > max(3.0, 3.5 * typical, 2.5 * np.percentile(neighbors, 75)):
            candidates.append((i, step, typical))
    return sorted(candidates, key=lambda candidate: candidate[1], reverse=True)


class _FlowFrames:
    def __init__(self, frames, directory, masks, size, cancel):
        self.frames = frames
        self.directory = Path(directory)
        self.masks = Path(masks) if masks is not None else None
        self.size = np.asarray(size)
        self.proxy = np.maximum(1, np.rint(self.size * min(1.0, 1280 / max(size))).astype(int))
        self.scale = self.proxy / self.size
        self.cancel = cancel
        self.images = {}
        self.mattes = {}

    def image(self, index):
        check_cancel(self.cancel)
        if index not in self.images:
            path = self.directory / self.frames[index]["file_name"]
            data = read_gray(path)
            if data.shape != tuple(self.size[::-1]):
                raise ValueError("The plate size changed during camera stabilization.")
            self.images[index] = cv2.resize(data, tuple(self.proxy), interpolation=cv2.INTER_AREA)
        return self.images[index]

    def mask(self, index):
        if index not in self.mattes:
            path = None if self.masks is None else self.masks / (self.frames[index]["file_name"] + ".png")
            matte = read_gray(path) if path is not None and path.is_file() else None
            if matte is not None and matte.shape != tuple(self.size[::-1]):
                raise ValueError("The matte size changed during camera stabilization.")
            self.mattes[index] = matte
        return self.mattes[index]

    def track(self, source, target, xy):
        a, b = self.image(source), self.image(target)
        moved, found, photo = cv2.calcOpticalFlowPyrLK(a, b, xy, None, **_FLOW)
        if moved is None:
            return xy, np.zeros(len(xy), dtype=bool)
        back, returned, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, **_FLOW)
        if back is None:
            return moved, np.zeros(len(xy), dtype=bool)
        valid = (found.ravel().astype(bool) & returned.ravel().astype(bool) & (photo.ravel() < 18)
                 & (np.linalg.norm(back[:, 0] - xy[:, 0], axis=1) < .45)
                 & np.isfinite(moved[:, 0]).all(axis=1))
        pixels = np.floor((moved[valid, 0] + .5) / self.scale).astype(int)
        within = ((pixels >= 0) & (pixels < self.size)).all(axis=1)
        matte = self.mask(target)
        if matte is not None:
            xs, ys = pixels[within].T
            within[within] = matte[ys, xs] != 0
        valid[valid] = within
        return moved, valid


def _measured_step(left, frames, poses, positions, flow, calibration, step):
    measured = []
    for source, target in ((left, left + 1), (left + 1, left)):
        reference = _reference(frames[source], positions, flow.size, flow.scale)
        if reference is None:
            return None
        result = _localize(reference, flow.image(source), flow.image(target),
                           flow.mask(target), flow.scale, calibration)
        if (result is None or result["observation_count"] < 30
                or result["p95_error_px"] > max(2.25, 1.75 / min(flow.scale))):
            return None
        measured.append(np.asarray(result["world_from_camera"]))
    predicted_right, predicted_left = measured
    delta_a = poses[left][:3, :3].T @ predicted_right[:3, :3]
    delta_b = predicted_left[:3, :3].T @ poses[left + 1][:3, :3]
    measured_angle = max(_angle(np.eye(3), delta_a), _angle(np.eye(3), delta_b))
    if measured_angle > .5 * step:
        return None
    # Local landmark maps can disagree slightly on the small measured move.
    # Bound the extra allowance by the angle both directions already refute.
    allowance = min(1.75, .20 * (step - measured_angle))
    if _angle(delta_a, delta_b) > max(.75, .5 * measured_angle, allowance):
        return None
    return predicted_right, predicted_left, measured_angle


def _bridge_observations(left, lo, hi, frames, flow):
    indexes = range(max(lo, left - 6), min(hi, left + 10) + 1)
    existing = {index: {row[0] for row in frames[index]["observations"]} for index in indexes}
    measurements = defaultdict(list)
    for a in indexes:
        for b in indexes:
            if not (min(a, b) <= left < max(a, b)) or abs(a - b) > 8:
                continue
            rows = [row for row in frames[a]["observations"] if row[0] not in existing[b]
                    and row[3] <= 2.0 / min(flow.scale)]
            if len(rows) < 12:
                continue
            if len(rows) > _MAX_FRAME_OBSERVATIONS:
                rows = sorted(rows, key=lambda row: row[3])[:_MAX_FRAME_OBSERVATIONS]
            xy = ((np.asarray(rows)[:, 1:3] * flow.scale - .5).astype(np.float32)).reshape(-1, 1, 2)
            moved, valid = flow.track(a, b, xy)
            for index, uv in zip(np.flatnonzero(valid), (moved[valid, 0] + .5) / flow.scale, strict=True):
                measurements[b, rows[index][0]].append(uv)
    bridge = defaultdict(list)
    for (index, point), values in measurements.items():
        if len(values) < 2 and index not in (left, left + 1):
            continue
        uv = np.median(values, axis=0)
        if np.max(np.linalg.norm(values - uv, axis=1)) <= .75 / min(flow.scale):
            bridge[index].append((point, uv[0], uv[1]))
    return bridge


def _heldout_tracks(left, lo, hi, flow):
    """Collect image tracks distinct from the SIFT landmarks used in the fit."""
    start, finish = max(lo, left - 8), min(hi, left + 10)
    controls = (start, start + 2, start + 4, finish - 4, finish - 2, finish)
    if controls[2] >= left or controls[3] <= left + 1:
        return None
    mask = flow.mask(start)
    if mask is not None:
        mask = cv2.resize(mask, tuple(flow.proxy), interpolation=cv2.INTER_NEAREST)
    xy = cv2.goodFeaturesToTrack(flow.image(start), maxCorners=600, qualityLevel=.018, minDistance=5, mask=mask)
    if xy is None:
        return None
    samples = {start: (xy[:, 0] + .5) / flow.scale}
    good = np.ones(len(xy), dtype=bool)
    for i in range(start + 1, finish + 1):
        xy, valid = flow.track(i - 1, i, xy)
        good &= valid
        if i in controls or i in (left, left + 1):
            samples[i] = (xy[:, 0] + .5) / flow.scale
        if np.count_nonzero(good) < 24:
            return None
    return controls, {i: uv[good] for i, uv in samples.items()}


def _heldout_error(poses, camera, calibration, controls, samples, left):
    matrix, distortion = calibration
    rows = []
    for i in controls:
        projection = np.linalg.inv(poses[i])[:3]
        uv = cv2.undistortPoints(samples[i].reshape(-1, 1, 2), matrix, distortion)[:, 0]
        rows.extend(uv[:, axis, None] * projection[2] - projection[axis] for axis in (0, 1))
    _, _, vectors = np.linalg.svd(np.asarray(rows).transpose(1, 0, 2), full_matrices=False)
    valid = np.abs(vectors[:, -1, 3]) > 1e-8
    xyz = vectors[valid, -1, :3] / vectors[valid, -1, 3:4]
    residuals = []
    for i in (left, left + 1):
        pred, visible = project_points(camera, poses[i], xyz)
        if np.count_nonzero(visible) < 24:
            return None
        errors = np.linalg.norm(pred[visible] - samples[i][valid][visible], axis=1)
        residuals.append(float(np.percentile(errors, 95)))
    return max(residuals)


@dataclass(frozen=True)
class _PoseChart:
    """Coordinate system close to the local optical axis for a stable six-vector."""

    basis: np.ndarray
    origin: np.ndarray

    def point(self, xyz):
        return (np.asarray(xyz) - self.origin) @ self.basis.T

    def pose_parameters(self, pose):
        rotation = pose[:3, :3].T @ self.basis.T
        return np.r_[cv2.Rodrigues(rotation)[0].ravel(), -rotation @ self.point(pose[:3, 3])]

    def pose(self, parameters):
        rotation = cv2.Rodrigues(parameters[:3])[0]
        result = np.eye(4)
        result[:3, :3] = self.basis.T @ rotation.T
        result[:3, 3] = self.origin - result[:3, :3] @ parameters[3:]
        return result


def _sparse_fit(frames, poses, points, bridge, left, lo, hi, calibration, measured, pixel_scale, cancel):
    from scipy.optimize import least_squares
    from scipy.sparse import coo_matrix

    matrix, distortion = calibration
    active = range(lo, hi + 1)
    neighbors = range(lo - 1, hi + 2)
    anchor = poses[left]
    visible = np.asarray([points[row[0]] for row in frames[left]["observations"]])
    depth = np.median(np.linalg.norm(visible - anchor[:3, 3], axis=1))
    if not np.isfinite(depth) or depth <= 1e-8:
        return None
    chart = _PoseChart(anchor[:3, :3].T, anchor[:3, 3] + depth * anchor[:3, 2])
    parameters = np.zeros((len(frames), 6))
    depth_weight = np.r_[np.ones(3), np.full(3, 1. / depth)]
    predicted_right, predicted_left, _ = measured
    target_delta = (
        chart.pose_parameters(predicted_right) - chart.pose_parameters(poses[left])
        + chart.pose_parameters(poses[left + 1]) - chart.pose_parameters(predicted_left)
    ) * .5
    local_count = defaultdict(int)
    total_count = defaultdict(int)
    for i, frame in enumerate(frames):
        check_cancel(cancel)
        if poses[i] is not None and frame["camera_id"] == frames[left]["camera_id"]:
            for point, *_ in frame["observations"]:
                total_count[point] += 1
                if i in active:
                    local_count[point] += 1
    bridge_ids = {point for rows in bridge.values() for point, *_ in rows}
    moving = [point for point, count in local_count.items()
              if total_count[point] >= 3 and (count >= 2 or point in bridge_ids)]
    moving.sort(key=lambda point: (point in bridge_ids, local_count[point], total_count[point]), reverse=True)
    order = {point: row for row, point in enumerate(moving[:_MAX_POINTS])}
    if len(order) < 30:
        return None
    frame_params = len(active) * 6
    pc = np.arange(6)
    rc = np.arange(3)
    observations, holdouts = {}, {}
    external_counts = defaultdict(int)
    for i, frame in enumerate(frames):
        check_cancel(cancel)
        if poses[i] is None or frame["camera_id"] != frames[left]["camera_id"]:
            continue
        rows = [row for row in frame["observations"] if i in active or row[0] in order]
        if i in active and len(rows) > _MAX_FRAME_OBSERVATIONS:
            keep = np.linspace(0, len(rows) - 1, _MAX_FRAME_OBSERVATIONS, dtype=int)
            rows = [rows[j] for j in keep]
        if i not in active:
            selected_rows = []
            for row in rows:
                if external_counts[row[0]] < _MAX_EXTERNAL_OBSERVATIONS:
                    external_counts[row[0]] += 1
                    selected_rows.append(row)
            rows = selected_rows
        if not rows:
            continue
        if i in active:
            keep = np.random.default_rng(713 + i).random(len(rows)) >= .20
            holdouts[i] = {int(row[0]) for row, use in zip(rows, keep, strict=True) if not use}
            rows = [row for row, use in zip(rows, keep, strict=True) if use]
        rows = [row[:3] for row in rows] + bridge.get(i, [])
        xyz = chart.point([points[point] for point, *_ in rows])
        uv = np.asarray([row[1:3] for row in rows])
        indices = np.asarray([order.get(row[0], -1) for row in rows])
        observations[i] = xyz, uv, indices
    for i in set(observations) | set(neighbors):
        parameters[i] = chart.pose_parameters(poses[i])
    row = 0
    structure = []
    jac_rows, jac_cols = [], []
    for i, (xyz, uv, index) in observations.items():
        n = 2 * len(uv)
        moving_points = np.flatnonzero(index >= 0)
        structure.append((i, xyz, uv, index, moving_points, slice(row, row + n)))
        indices = np.arange(row, row + n)
        if i in active:
            jac_rows.extend(np.repeat(indices, 6))
            jac_cols.extend(np.tile(pc + (i - lo) * 6, n))
        if moving_points.size:
            jac_rows.extend(np.repeat(indices.reshape(-1, 2)[moving_points].ravel(), 3))
            columns = rc[None, :] + frame_params + 3 * index[moving_points, None]
            jac_cols.extend(np.repeat(columns, 2, axis=0).ravel())
        row += n
    data_size = row
    constraints = []
    seam_weight = 700. / pixel_scale
    smooth_weight = 250. / pixel_scale
    constraints.append(((left, left + 1), np.array([-seam_weight, seam_weight]), seam_weight * target_delta))
    for i in range(lo - 1, hi):
        constraints.append(((i, i + 1, i + 2), np.array([1., -2., 1.]) * smooth_weight, np.zeros(6)))
    constraint_jacobian = []
    for indices, coefficients, _ in constraints:
        for index, coefficient in zip(indices, coefficients, strict=True):
            if index in active:
                jac_rows.extend(pc + row)
                jac_cols.extend(pc + (index - lo) * 6)
                constraint_jacobian.extend(coefficient * depth_weight)
        row += 6
    shape = (row, frame_params + 3 * len(order))
    jac_rows, jac_cols = np.asarray(jac_rows), np.asarray(jac_cols)

    def evaluate(values, derivative=False):
        check_cancel(cancel)
        parameters[lo:hi + 1] = values[:frame_params].reshape(-1, 6)
        point_params = values[frame_params:].reshape(-1, 3)
        residuals = np.empty(shape[0])
        blocks = []
        for index, xyz, uv, rows, chosen, section in structure:
            rotation, translation = parameters[index, :3], parameters[index, 3:]
            xyz[chosen] = point_params[rows[chosen]]
            projected, jacobian = cv2.projectPoints(xyz, rotation, translation, matrix, distortion)
            residuals[section] = (projected[:, 0] - uv).ravel()
            if derivative:
                if index in active:
                    blocks.append(jacobian[:, :6].ravel())
                if chosen.size:
                    camera_rotation = cv2.Rodrigues(rotation)[0]
                    blocks.append((jacobian[:, 3:6].reshape(-1, 2, 3)[chosen] @ camera_rotation).ravel())
        offset = data_size
        for indices, coefficients, target in constraints:
            residuals[offset:offset + 6] = ((parameters[list(indices)] * coefficients[:, None]).sum(axis=0)
                                             - target) * depth_weight
            offset += 6
        if derivative:
            blocks.append(np.asarray(constraint_jacobian))
            return coo_matrix((np.concatenate(blocks), (jac_rows, jac_cols)), shape=shape).tocsr()
        return residuals

    def loss(squares):
        # Keep a quadratic trajectory constraint and a robust image loss.
        root = np.sqrt(1. + squares[:data_size])
        result = np.empty((3, len(squares)))
        result[0, :data_size] = 2. * (root - 1.)
        result[1, :data_size] = 1. / root
        result[2, :data_size] = -.5 / root ** 3
        result[0, data_size:] = squares[data_size:]
        result[1, data_size:] = 1.
        result[2, data_size:] = 0.
        return result

    initial = np.r_[parameters[lo:hi + 1].ravel(), chart.point([points[point] for point in order]).ravel()]
    fit = least_squares(evaluate, initial, jac=lambda values: evaluate(values, True), loss=loss, f_scale=2.,
                        tr_solver="lsmr", x_scale="jac", max_nfev=35, ftol=.00005, gtol=.001)
    if not np.isfinite(fit.x).all():
        return None
    adjusted = list(poses)
    for i, values in zip(active, fit.x[:frame_params].reshape(-1, 6), strict=True):
        adjusted[i] = chart.pose(values)
    xyz = fit.x[frame_params:].reshape(-1, 3) @ chart.basis + chart.origin
    return adjusted, dict(zip(order, xyz, strict=True)), holdouts


def _p95(values):
    return float(np.percentile(values, 95)) if len(values) else None


def _accept_solution(solution, poses, adjusted, point_updates, bridge, holdouts, left, lo, hi, cancel):
    cameras = solution["cameras"]
    frames = []
    points = {point["id"]: point_updates.get(point["id"], point["xyz"]) for point in solution["points"]}
    before, after, held_before, held_after = [], [], [], []
    for index, frame in enumerate(solution["frames"]):
        check_cancel(cancel)
        rows = frame.get("observations", [])
        if not rows:
            frames.append(frame)
            continue
        before.extend(row[3] for row in rows)
        if not lo <= index <= hi and not any(row[0] in point_updates for row in rows):
            after.extend(row[3] for row in rows)
            frames.append(frame)
            continue
        if poses[index] is None:
            return None
        new_uv = bridge.get(index, ())
        native = [row[:3] for row in rows]
        measured = [*native, *new_uv]
        point_ids, u, v = zip(*measured, strict=True)
        xyz = np.asarray([points[point] for point in point_ids])
        camera = cameras[str(frame["camera_id"])]
        xy, visible = project_points(camera, adjusted[index], xyz)
        residuals = np.linalg.norm(xy - np.column_stack((u, v)), axis=1)
        n = len(native)
        if not visible[:n].all() or not np.isfinite(residuals[:n]).all():
            return None
        after.extend(residuals[:n])
        for row, error in zip(rows, residuals[:n], strict=True):
            if row[0] in holdouts.get(index, ()):
                held_before.append(row[3])
                held_after.append(error)
        if not lo <= index <= hi:
            updates = {}
        else:
            updates = dict(world_from_camera=adjusted[index].tolist(), pose_stabilized=True)
        accepted = [(*row, float(error)) for row, error, direct in zip(measured, residuals, visible, strict=True)
                    if direct and np.isfinite(error)]
        # Retain all native rows and append only the measured LK points supported by the final model.
        allowance = max(2.5, .003 * max(solution["image_size"]))
        accepted = accepted[:n] + [row for row in accepted[n:] if row[-1] <= allowance]
        errors = [row[-1] for row in accepted]
        updates.update(observations=accepted, observation_count=len(accepted),
                       median_error_px=float(np.median(errors)), p95_error_px=_p95(errors))
        if len(accepted) > n:
            updates["stabilization_flow_observations"] = len(accepted) - n
        frames.append(dict(frame, **updates))
    p95_before, p95_after = _p95(before), _p95(after)
    old_control, new_control = _p95(held_before), _p95(held_after)
    if (p95_before is None or old_control is None
            or p95_after > p95_before + max(.20, .08 * p95_before)
            or new_control > old_control + max(.9, .38 * old_control)):
        return None
    coordinates = [dict(point, xyz=points[point["id"]].tolist()) if point["id"] in point_updates else point
                   for point in solution["points"]]
    result = with_observation_stats(dict(solution, points=coordinates), frames)
    return result, (p95_before, p95_after, old_control, new_control)


def _repair(solution, frames, poses, points, left, step, typical, frames_dir, masks_dir, cancel):
    lens = frames[left]["camera_id"]
    camera = solution["cameras"][str(lens)]
    calibration = _projection_calibration(camera)
    lower, upper = max(1, left - _WINDOW_RADIUS), min(len(frames) - 2, left + _WINDOW_RADIUS)
    first, last = left, left + 1
    while first > lower and poses[first - 2] is not None and frames[first - 2]["camera_id"] == lens:
        first -= 1
    while last < upper and poses[last + 2] is not None and frames[last + 2]["camera_id"] == lens:
        last += 1
    if (left - first < 6 or last - left < 7
            or any(poses[i] is None or frames[i]["camera_id"] != lens
                   or len(frames[i]["observations"]) < 12 for i in range(first - 1, last + 2))):
        return None
    flow = _FlowFrames(frames, frames_dir, masks_dir, solution["image_size"], cancel)
    measured = _measured_step(left, frames, poses, points, flow, calibration, step)
    if measured is None:
        return None
    heldout = _heldout_tracks(left, first, last, flow)
    if heldout is None:
        return None
    old_flow = _heldout_error(poses, camera, calibration, *heldout, left)
    bridge = _bridge_observations(left, first, last, frames, flow)
    if old_flow is None or min(len(bridge[left]), len(bridge[left + 1])) < 24:
        return None
    fit = _sparse_fit(frames, poses, points, bridge, left, first, last, calibration, measured, min(flow.scale), cancel)
    if fit is None:
        return None
    adjusted, updates, controls = fit
    new_step = _angle(adjusted[left][:3, :3], adjusted[left + 1][:3, :3])
    covered = range(first - 1, last + 1)
    max_step = max(_angle(adjusted[i][:3, :3], adjusted[i + 1][:3, :3]) for i in covered)
    old_moves = np.linalg.norm(np.diff([pose[:3, 3] for pose in poses[first - 1:last + 2]], axis=0), axis=1)
    new_moves = np.linalg.norm(np.diff([pose[:3, 3] for pose in adjusted[first - 1:last + 2]], axis=0), axis=1)
    seam_index = left - first + 1
    old_move = float(old_moves[seam_index])
    new_move = float(new_moves[seam_index])
    allowed_move = max(.60 * old_move, 1.35 * np.max(np.delete(old_moves, seam_index)), 1e-8)
    new_flow = _heldout_error(adjusted, camera, calibration, *heldout, left)
    if (new_step > min(.55 * step, measured[2] + 1.5)
            or max_step > max(3.5 * typical, .55 * step)
            or np.max(new_moves) > allowed_move
            or new_flow is None or new_flow > .8 * old_flow):
        return None
    accepted = _accept_solution(solution, poses, adjusted, updates, bridge, controls, left, first, last, cancel)
    if accepted is None:
        return None
    repaired, metrics = accepted
    plate = lambda j: frames[j].get("plate_index", j)
    details = dict(
        boundary=[plate(left), plate(left + 1)], window=[plate(first), plate(last)],
        angle_before_deg=step, angle_after_deg=new_step, angle_measured_deg=measured[2],
        translation_before=old_move, translation_after=new_move,
        max_window_angle_after_deg=max_step,
        heldout_flow_p95_before_px=old_flow, heldout_flow_p95_after_px=new_flow,
        p95_before_px=metrics[0], p95_after_px=metrics[1],
        heldout_native_p95_before_px=metrics[2], heldout_native_p95_after_px=metrics[3],
    )
    return repaired, details


def stabilize_recovered_camera(solution, frames_dir, masks_dir=None, *, progress=None, cancel=None):
    """Replace a discontinuity only when measured image tracks support the replacement."""
    check_cancel(cancel)
    frames = solution.get("frames", ())
    recovered = {i for i, frame in enumerate(frames) if frame.get("pose_source") == "colmap_recovered"}
    if not (recovered or solution.get("summary", {}).get("recovered_frames")):
        return solution
    stabilized = list(solution.get("pose_stabilization", {}).get("seams", ()))
    plate_to_local = {frame.get("plate_index", i): i for i, frame in enumerate(frames)}
    excluded = {plate_to_local.get(seam["boundary"][0]) for seam in stabilized}

    def measured_poses(rows):
        return [np.asarray(frame["world_from_camera"], dtype=np.float64)
                if frame.get("world_from_camera") is not None and frame.get("pose_source") != INTERPOLATED_POSE
                else None for frame in rows]

    poses = measured_poses(frames)
    for left, step, typical in _candidate_seams(frames, poses, recovered, excluded)[:_MAX_SEAMS]:
        check_cancel(cancel)
        if left in excluded:
            continue
        points = {point["id"]: point["xyz"] for point in solution["points"]}
        plate = frames[left].get("plate_index", left) + 1
        report(progress, Message("Проверяю скачок камеры · {0}–{1}", plate, plate + 1))
        try:
            proposal = _repair(solution, frames, poses, points, left, step, typical, frames_dir, masks_dir, cancel)
        except InterruptedError:
            raise
        except (cv2.error, KeyError, OSError, ValueError, np.linalg.LinAlgError):
            continue
        if proposal is None:
            continue
        solution, seam = proposal
        frames = solution["frames"]
        poses = measured_poses(frames)
        stabilized.append(seam)
        excluded.update(range(max(0, left - 2 * _WINDOW_RADIUS), left + 2 * _WINDOW_RADIUS + 1))
        summary = {**solution["summary"], "stabilized_seams": len(stabilized),
                   "stabilized_frames": sum(bool(frame.get("pose_stabilized")) for frame in frames)}
        solution.update(summary=summary, pose_stabilization={"method": "verified_flow_local_bundle",
                                                             "seams": stabilized})
        report(progress, Message("Скачок камеры уточнён · {0:.2f}° → {1:.2f}°",
                                 seam["angle_before_deg"], seam["angle_after_deg"]))
    return solution
