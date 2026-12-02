"""Follow one planar surface with checked optical flow and reference matching."""

from typing import NamedTuple

import cv2
import numpy as np

from .i18n import Message
from .project import check_cancel, report


_FLOW = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .015),
}
_MIN_INLIERS = 8
_IMAGE_BORDER = 3
_MIN_VISIBLE_AREA = 64.
_MIN_VISIBLE_FRACTION = .025
_CLIP_EPSILON = .01


class _Pose(NamedTuple):
    transform: np.ndarray
    quad: np.ndarray
    visible: np.ndarray
    visible_area: float
    visible_fraction: float


def valid_quad(quad, minimum_area=.0005):
    return (quad.shape == (4, 2) and np.isfinite(quad).all() and np.abs(quad).max() < 100_000
            and cv2.isContourConvex(quad) and cv2.contourArea(quad, oriented=True) > minimum_area)


def _mask(shape, polygon):
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 255)
    return mask


def _within_frame(points, shape, border=0):
    size = np.float32(shape[::-1]) - 1.
    return np.all((points >= border) & (points <= size - border), axis=1)


def _flow(first, second, polygon):
    mask = _mask(first.shape, polygon)
    mask[:_IMAGE_BORDER] = mask[-_IMAGE_BORDER:] = 0
    mask[:, :_IMAGE_BORDER] = mask[:, -_IMAGE_BORDER:] = 0
    points = cv2.goodFeaturesToTrack(first, 200, .008, 5., mask=mask, blockSize=5)
    if points is None or len(points) < _MIN_INLIERS:
        return None

    forward, status, error = cv2.calcOpticalFlowPyrLK(first, second, points, None, **_FLOW)
    if forward is None:
        return None
    match = (status.ravel().astype(bool) & _within_frame(forward[:, 0], second.shape, _IMAGE_BORDER)
             & (error.ravel() < 32.))
    old, new = points[match], forward[match]
    if len(old) < _MIN_INLIERS:
        return None

    backward, status, _ = cv2.calcOpticalFlowPyrLK(second, first, new, None, **_FLOW)
    if backward is None:
        return None
    match = status.ravel().astype(bool) & (np.linalg.norm(backward[:, 0] - old[:, 0], axis=1) < 1.5)
    old, new = old[match, 0], new[match, 0]
    return (old, new) if len(old) >= _MIN_INLIERS else None


def _projection(anchor, transform, window, anchor_area):
    projected = np.column_stack((anchor, np.ones(4))) @ transform.T
    depth = projected[:, 2]
    # A homography with a pole in or close to the plane extrapolates unstable corners.
    scale = np.abs(depth).max()
    if (not np.isfinite(projected).all() or scale == 0. or
            not (np.all(depth > .04 * scale) or np.all(depth < -.04 * scale))):
        return None
    quad = (projected[:, :2] / depth[:, None]).astype(np.float32)
    if not valid_quad(quad, 25.):
        return None
    area = cv2.contourArea(quad)
    if not .10 * anchor_area <= area <= 10. * anchor_area:
        return None
    if np.all((quad >= window[0]) & (quad <= window[2])):
        return _Pose(transform, quad, quad, area, 1.)
    visible_area, visible = cv2.intersectConvexConvex(quad, window)
    if (visible is None or not np.isfinite(visible_area) or
            visible_area < max(_MIN_VISIBLE_AREA, _MIN_VISIBLE_FRACTION * area)):
        return None
    visible = visible.reshape(-1, 2)
    if (len(visible) < 3 or not np.isfinite(visible).all() or
            np.any(visible < window[0] - _CLIP_EPSILON) or np.any(visible > window[2] + _CLIP_EPSILON)):
        return None
    return _Pose(transform, quad, np.clip(visible, window[0], window[2]), visible_area, min(1., visible_area / area))


def _supported(old, new, inliers, old_area, new_area, *, minimum, agreement, coverage):
    if inliers is None:
        return False
    good = inliers.ravel().astype(bool)
    if good.sum() < minimum or good.mean() < agreement:
        return False
    for points, area in ((old[good], old_area), (new[good], new_area)):
        hull = cv2.convexHull(points)
        if cv2.contourArea(hull) < max(20., coverage * area) or min(cv2.minAreaRect(hull)[1]) < 4.:
            return False
    return True


def _reasonable_edge_step(previous, pose, old, new, inliers):
    if previous.visible_fraction == pose.visible_fraction == 1.:
        return True
    # Off-screen corners should not jump much farther than the motion supported by the visible points.
    good = inliers.ravel().astype(bool)
    observed = np.median(np.linalg.norm(new[good] - old[good], axis=1))
    diagonal = np.linalg.norm(np.ptp(previous.quad, axis=0))
    shift = np.linalg.norm(pose.quad - previous.quad, axis=1).max()
    return shift <= 3. * observed + max(12., .12 * diagonal)


def _advance(first, second, previous, anchor, window, area):
    matches = _flow(first, second, previous.visible)
    if matches is None:
        return None
    old, new = matches
    if previous.visible_fraction >= .45:
        matrix, inliers = cv2.findHomography(old, new, cv2.RANSAC, 2., maxIters=1000, confidence=.995)
        if matrix is not None:
            pose = _projection(anchor, matrix @ previous.transform, window, area)
            if (pose is not None and pose.visible_fraction >= .45 and
                    _supported(old, new, inliers, previous.visible_area, pose.visible_area,
                               minimum=_MIN_INLIERS, agreement=.5, coverage=.04)
                    and _reasonable_edge_step(previous, pose, old, new, inliers)):
                return pose

    # A small visible strip is insufficient for an eight-parameter fit. Keep the
    # existing perspective and estimate only translation, rotation and uniform scale.
    affine, inliers = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC, ransacReprojThreshold=2.,
                                                maxIters=1000, confidence=.995)
    if affine is None:
        return None
    scale = np.linalg.norm(affine[:, 0])
    if not .65 <= scale <= 1.55:
        return None
    transform = np.vstack((affine, (0., 0., 1.))) @ previous.transform
    pose = _projection(anchor, transform, window, area)
    if (pose is not None and
            _supported(old, new, inliers, previous.visible_area, pose.visible_area,
                       minimum=_MIN_INLIERS, agreement=.55, coverage=.05)
            and _reasonable_edge_step(previous, pose, old, new, inliers)):
        return pose
    return None


class _ReferenceMatcher:
    """Match an untracked image directly to the anchored surface."""

    def __init__(self, gray, polygon):
        self.detector = cv2.SIFT_create(nfeatures=2200, contrastThreshold=.025)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        x, y, width, height = cv2.boundingRect(polygon)
        offset = np.float32((x, y))
        crop = gray[y:y + height, x:x + width]
        features, self.descriptors = self.detector.detectAndCompute(crop, _mask(crop.shape, polygon - offset))
        self.points = np.float32([feature.pt for feature in features]).reshape(-1, 2) + offset

    def find(self, gray, anchor, window, area):
        if len(self.points) < 10 or int(gray.max()) - int(gray.min()) < 10:
            return None
        features, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) < 10:
            return None
        reverse = {match.queryIdx: match.trainIdx for match in self.matcher.match(descriptors, self.descriptors)}
        good = [best for best, other in self.matcher.knnMatch(self.descriptors, descriptors, k=2)
                if best.distance < .73 * other.distance and reverse[best.trainIdx] == best.queryIdx]
        if len(good) < 10:
            return None
        old = self.points[[match.queryIdx for match in good]]
        new = np.float32([features[match.trainIdx].pt for match in good])
        matrix, inliers = cv2.findHomography(old, new, cv2.RANSAC, 2., maxIters=2000, confidence=.995)
        if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-7:
            return None
        pose = _projection(anchor, matrix, window, area)
        if pose is None:
            return None
        reference_region = cv2.perspectiveTransform(pose.visible[None], np.linalg.inv(matrix))[0]
        reference_area = cv2.contourArea(reference_region)
        if _supported(old, new, inliers, reference_area, pose.visible_area, minimum=10, agreement=.65, coverage=.09):
            return pose
        return None


def track_quad(stream, first, last, reference, corners, *, max_side, cancel=None, progress=None):
    def gray(index):
        plate = stream.sample(index, max_side=max_side, cancel=cancel, readonly=True).pixels
        return cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY)

    check_cancel(cancel)
    original = gray(reference)
    height, width = original.shape
    if min(width, height) < 8:
        raise ValueError(Message("Для планарного трекинга нужны кадры не меньше 8 × 8 px."))
    scale = np.array((width - 1, height - 1), np.float32)
    window = np.float32(((0, 0), (1, 0), (1, 1), (0, 1))) * scale
    anchor = corners * scale
    if not valid_quad(anchor, 25.):
        raise ValueError(Message("Плоскость слишком мала в разрешении анализа."))
    anchor_area = cv2.contourArea(anchor)
    initial = _projection(anchor, np.eye(3), window, anchor_area)
    if initial is None:
        raise ValueError(Message("Плоскость слишком мала в разрешении анализа."))
    matcher = None
    count = last - first + 1
    quads = {str(reference): corners.tolist()}
    done = 1
    report(progress, Message("Планарный трекинг · {0} / {1}", done, count))

    for indices in (range(reference + 1, last + 1), range(reference - 1, first - 1, -1)):
        previous, pose = original, initial
        for index in indices:
            check_cancel(cancel)
            current = gray(index)
            pose = _advance(previous, current, pose, anchor, window, anchor_area) if pose is not None else None
            if pose is None:
                if matcher is None:
                    matcher = _ReferenceMatcher(original, initial.visible)
                pose = matcher.find(current, anchor, window, anchor_area)
            if pose is not None:
                quads[str(index)] = (pose.quad / scale).tolist()
            previous = current
            done += 1
            if done % 5 == 0 or done == count:
                report(progress, Message("Планарный трекинг · {0} / {1}", done, count))

    check_cancel(cancel)
    return quads
