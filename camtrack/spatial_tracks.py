"""Lift static plate tracks to 3D and optionally refine registered camera poses."""

from collections import defaultdict
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .camera_gaps import INTERPOLATED_POSE
from .i18n import Message
from .project import check_cancel, with_observation_stats
from .solver import _projection_calibration, project_points


MIN_ANGLE = 1.5
COLOR = (90, 215, 255)


@dataclass(frozen=True)
class TrackFit:
    status: str
    views: int = 0
    xyz: tuple | None = None
    observations: tuple = ()  # plate index, measured x/y, source pixel residual
    rms_px: float = 0.
    parallax_deg: float = 0.


def plate_index(frame):
    return frame.get("plate_index", frame["index"])


def _subset(size, limit):
    return np.linspace(0, size - 1, min(size, limit), dtype=int)


def _angle(rays):
    sampled = rays[_subset(len(rays), 28)]
    return math.degrees(math.acos(float(np.clip((sampled @ sampled.T).min(), -1, 1))))


def _ray_intersection(centres, normals, weights=None):
    a = normals if weights is None else normals * weights[:, None, None]
    return np.linalg.solve(a.sum(axis=0), np.einsum("nij,nj->i", a, centres))


def _fit_track(track, frames, cameras, predicate):
    views = [(index, sample, frames[index]) for index, sample in sorted(track.samples.items())
             if index in frames and predicate(index)]
    count = len(views)
    if count < 3:
        return TrackFit("few_views", count)
    indices = np.array([entry[0] for entry in views], dtype=int)
    uv = np.array([(sample.x, sample.y) for _, sample, _ in views], dtype=float)
    poses = np.array([frame["world_from_camera"] for _, _, frame in views], dtype=float)
    centres, rotations = poses[:, :3, 3], poses[:, :3, :3]
    if not np.isfinite(poses).all() or np.linalg.norm(np.ptp(centres, axis=0)) <= 1e-9:
        return TrackFit("low_parallax", count)

    groups = defaultdict(list)
    for i, (_, _, frame) in enumerate(views):
        groups[str(frame["camera_id"])].append(i)
    ideal, focal = np.empty_like(uv), np.zeros(count)
    intrinsics = {}
    for key, group in groups.items():
        matrix, distortion = _projection_calibration(cameras[key])
        intrinsics[key] = matrix, distortion
        ideal[group] = cv2.undistortPointsIter(uv[group].reshape(-1, 1, 2), matrix, distortion,
                                             None, None, (3, 40, 1e-9)).reshape(-1, 2)
        focal[group] = min(matrix[0, 0], matrix[1, 1])
    rays = np.einsum("nij,nj->ni", rotations, np.column_stack((ideal, np.ones(count))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    angle = _angle(rays)
    if not math.isfinite(angle) or angle < MIN_ANGLE:
        return TrackFit("low_parallax", count, parallax_deg=angle if math.isfinite(angle) else 0.)
    normals = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    threshold = float(np.clip(max(cameras[str(views[0][2]["camera_id"])]["width"],
                                  cameras[str(views[0][2]["camera_id"])]["height"]) / 800, 2.25, 4.))

    def errors(xyz, distorted=False):
        local = np.einsum("ni,nij->nj", xyz - centres, rotations)
        z = local[:, 2]
        if distorted:
            pixels = np.empty_like(uv)
            for key, group in groups.items():
                matrix, distortion = intrinsics[key]
                pixels[group] = cv2.projectPoints(local[group], np.zeros(3), np.zeros(3), matrix,
                                                   distortion)[0].reshape(-1, 2)
            result = np.linalg.norm(pixels - uv, axis=1)
        else:
            normalized = local[:, :2] / np.maximum(z[:, None], 1e-9)
            result = np.linalg.norm(normalized - ideal, axis=1) * focal
        result[(z <= 1e-8) | ~np.isfinite(result)] = np.inf
        return result, z

    best = None
    sample = _subset(count, 13)
    min_cosine = math.cos(math.radians(MIN_ANGLE))
    for pos, first in enumerate(sample):
        for second in sample[pos + 1:]:
            if rays[first] @ rays[second] > min_cosine:
                continue
            pair = [first, second]
            try:
                proposal = _ray_intersection(centres[pair], normals[pair])
            except np.linalg.LinAlgError:
                continue
            residuals, _ = errors(proposal)
            good = residuals <= threshold
            if good.sum() < 3:
                continue
            score = (int(good.sum()), -float(np.median(residuals[good])))
            if best is None or score > best[0]:
                best = score, proposal
    needed = max(3, math.ceil(.75 * count))
    if best is None or best[0][0] < needed:
        return TrackFit("inconsistent", count, parallax_deg=angle)
    xyz = best[1]
    for _ in range(3):
        residuals, depths = errors(xyz, distorted=True)
        good = residuals <= threshold
        if good.sum() < needed:
            break
        weights = np.square(focal[good] / depths[good])
        try:
            xyz = _ray_intersection(centres[good], normals[good], weights)
        except np.linalg.LinAlgError:
            break
    residuals, _ = errors(xyz, distorted=True)
    good = residuals <= threshold
    if good.sum() < needed:
        return TrackFit("inconsistent", count, parallax_deg=angle)
    angle = _angle(rays[good])
    if angle < MIN_ANGLE:
        return TrackFit("low_parallax", count, parallax_deg=angle)
    observations = tuple((int(index), float(x), float(y), float(error))
                         for index, (x, y), error in zip(indices[good], uv[good], residuals[good]))
    return TrackFit("accepted", count, tuple(map(float, xyz)), observations,
                    float(np.sqrt(np.mean(residuals[good] ** 2))), angle)


def _posed_frames(solution):
    cameras = solution.get("cameras", {})
    return {plate_index(frame): frame for frame in solution.get("frames", ())
            if frame.get("world_from_camera") is not None and str(frame.get("camera_id")) in cameras
            and frame.get("pose_source") != INTERPOLATED_POSE}


def fit_tracks(solution, tracks, *, cancel=None):
    if not solution:
        return {}
    frames = _posed_frames(solution)
    results = {}
    for track in tracks:
        if not track.static:
            continue
        check_cancel(cancel)
        try:
            results[track.id] = _fit_track(track, frames, solution["cameras"], lambda _: True)
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            results[track.id] = TrackFit("inconsistent")
    return results


def landmark_rows(tracks, estimates):
    return [{"id": -track.id, "name": track.name or f"Point {track.id}", "xyz": estimate.xyz, "rgb": COLOR,
             "source": "manual_2d", "user_track_id": track.id, "error_px": estimate.rms_px,
             "track_length": len(estimate.observations), "parallax_deg": estimate.parallax_deg}
            for track in tracks if (estimate := estimates.get(track.id)) and estimate.xyz is not None]


def landmark_observations(estimates):
    result = defaultdict(list)
    for ident, estimate in estimates.items():
        for index, x, y, error in estimate.observations:
            result[index].append([-ident, x, y, error])
    return result


def include_landmarks(solution, rows, observations):
    if not rows:
        return solution
    frames = []
    for frame in solution["frames"]:
        extra = observations.get(plate_index(frame))
        frames.append(dict(frame, observations=[*frame["observations"], *extra],
                           observation_count=len(frame["observations"]) + len(extra)) if extra else frame)
    return dict(solution, frames=frames, points=[*solution["points"], *rows])


def _errors(camera, pose, xyz, uv):
    xy, visible = project_points(camera, pose, xyz)
    error = np.linalg.norm(xy - uv, axis=1)
    error[~visible] = np.inf
    return error


def _refine_pose(frame, camera, auto_points, manual):
    rows = [row for row in frame["observations"] if row[0] in auto_points]
    if len(rows) < 32 or len(manual) < 3:
        return frame
    orig = np.asarray(frame["world_from_camera"])
    xyz = np.asarray([auto_points[row[0]] for row in rows], dtype=float)
    uv = np.asarray([row[1:3] for row in rows], dtype=float)
    ux = np.asarray([row[0] for row in manual], dtype=float)
    uy = np.asarray([row[1] for row in manual], dtype=float)
    spread = np.ptp(uy, axis=0) / (camera["width"], camera["height"])
    if max(spread) < .08 or min(spread) < .018:
        return frame
    ubefore = _errors(camera, orig, ux, uy)
    inliers = ubefore <= 5.
    if inliers.sum() < 3:
        return frame
    ux, uy, ubefore = ux[inliers], uy[inliers], ubefore[inliers]
    before = _errors(camera, orig, xyz, uv)
    # Some automatic points are reserved for validation and never enter this pose fit.
    slots = np.arange(len(rows))
    controls = (slots % 3 == 0) & np.isfinite(before)
    fit = slots[(slots % 3 != 0) & (before <= 4.)]
    if controls.sum() < 10 or len(fit) < 16:
        return frame
    fit = fit[_subset(len(fit), 64)]
    matrix, distortion = _projection_calibration(camera)
    world_to_cam = np.linalg.inv(orig)
    rotation = cv2.Rodrigues(world_to_cam[:3, :3])[0]
    translation = world_to_cam[:3, 3].copy()
    try:
        rv, tv = cv2.solvePnPRefineLM(np.vstack((xyz[fit], ux)), np.vstack((uv[fit], uy)), matrix,
                                      distortion, rotation, translation)
    except cv2.error:
        return frame
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(rv)[0]
    transform[:3, 3] = tv.ravel()
    candidate = np.linalg.inv(transform)
    angle = np.degrees(np.linalg.norm(cv2.Rodrigues(candidate[:3, :3] @ orig[:3, :3].T)[0]))
    depth = np.median((xyz[fit] - orig[:3, 3]) @ orig[:3, 2])
    if (not np.isfinite(candidate).all() or angle > 2
            or np.linalg.norm(candidate[:3, 3] - orig[:3, 3]) > .02 * depth):
        return frame
    after = _errors(camera, candidate, xyz, uv)
    if not np.isfinite(after).all():
        return frame
    # Require a real improvement on hand tracks, with no regression on automatic controls or the full frame.
    uafter = _errors(camera, candidate, ux, uy)
    if np.median(uafter) > np.median(ubefore) - .015:
        return frame
    for group in (controls, np.isfinite(before)):
        if np.any(np.percentile(after[group], [50, 95]) > np.percentile(before[group], [50, 95]) + 1e-5):
            return frame
    errors = {row[0]: float(e) for row, e in zip(rows, after)}
    observations = [[point_id, x, y, errors.get(point_id, error)] for point_id, x, y, error in frame["observations"]]
    median, p95 = np.percentile([row[3] for row in observations], [50, 95])
    return dict(frame, world_from_camera=candidate.tolist(), observations=observations,
                median_error_px=float(median), p95_error_px=float(p95))


def refine_camera_with_tracks(solution, tracks, *, progress=None, cancel=None):
    tracks = [track for track in tracks if track.static]
    if not tracks:
        return solution
    frames = _posed_frames(solution)
    posed = solution["cameras"]
    estimates = fit_tracks(solution, tracks, cancel=cancel)
    accepted = {ident for ident, fit in estimates.items() if fit.xyz is not None}
    revised = solution
    changed = 0
    if len(accepted) >= 3:
        matches = defaultdict(list)
        for track in tracks:
            if track.id not in accepted:
                continue
            check_cancel(cancel)
            verified = {row[0] for row in estimates[track.id].observations}
            for parity in (0, 1):
                # Keep the frame being refined out of the triangulation of its manual anchors.
                try:
                    fit = _fit_track(track, frames, posed, lambda index: index % 2 == parity)
                except (cv2.error, ValueError, np.linalg.LinAlgError):
                    continue
                if fit.xyz is None:
                    continue
                for index, sample in track.samples.items():
                    if index in verified and index % 2 != parity:
                        matches[index].append((fit.xyz, (sample.x, sample.y)))
        points = {point["id"]: point["xyz"] for point in solution["points"]}
        candidate_frames = []
        for frame in solution["frames"]:
            check_cancel(cancel)
            index = plate_index(frame)
            result = (_refine_pose(frame, posed[str(frame["camera_id"])], points, matches[index])
                      if index in frames and index in matches else frame)
            changed += result is not frame
            candidate_frames.append(result)
        if changed:
            candidate = with_observation_stats(solution, candidate_frames)
            previous, updated = solution["summary"], candidate["summary"]
            if any(previous.get(k) is not None and updated[k] > previous[k] + 1e-5
                   for k in ("median_error_px", "p95_error_px")):
                changed = 0
            else:
                revised = candidate
    if progress:
        progress(Message("Пользовательские 3D-точки · принято {0} из {1} · уточнено поз {2}",
                         len(accepted), len(tracks), changed))
    return dict(revised, point_track_refinement={"accepted_tracks": len(accepted), "checked_tracks": len(tracks),
                                                "updated_poses": changed})
