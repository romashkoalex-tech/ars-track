"""Select a geometrically supported seed for a shot moving along the optical axis."""

from bisect import bisect_left
from contextlib import closing
from pathlib import Path
import sqlite3

import cv2
import numpy as np


def _grid_coverage(points, size):
    cells = np.clip((points * (4 / size)).astype(int), 0, 3)
    return np.unique(cells[:, 0] + 4 * cells[:, 1]).size


def _has_forward_parallax(first, second, intrinsic, size):
    # A pan, a zoom or a single plane can fit a homography even when many
    # features move. Require independent, spatially distributed depth evidence.
    _, planar = cv2.findHomography(first, second, cv2.RANSAC, 4.0)
    if planar is None or planar.mean() > 0.85:
        return False
    essential, inliers = cv2.findEssentialMat(
        first, second, intrinsic, method=cv2.RANSAC, prob=0.999, threshold=2.5,
    )
    if essential is None or essential.shape != (3, 3) or inliers is None:
        return False
    count, rotation, translation, visible, _ = cv2.recoverPose(
        essential, first, second, intrinsic, distanceThresh=1000.0, mask=inliers,
    )
    if count < max(100, 0.6 * len(first)) or abs(translation[2, 0]) < 0.95:
        return False

    def rays(points):
        normalized = cv2.undistortPoints(points[:, None], intrinsic, None).reshape(-1, 2)
        return np.column_stack((normalized, np.ones(len(points))))

    # Compare bearings in the same camera axes. The angle remaining after
    # rotation is the angle available for triangulating that observation.
    a, b = rays(first) @ rotation.T, rays(second)
    angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1))
    support = (visible.ravel() != 0) & (planar.ravel() == 0) & (angle >= np.deg2rad(1.5))
    return (support.sum() >= max(40, 0.08 * len(first))
            and min(_grid_coverage(first[support], size), _grid_coverage(second[support], size)) >= 6)


def find_forward_pairs(database: Path, names: list[str], check_cancel, limit=4):
    """Collect distinct validated seeds and close the DB before the mapper writes to it."""
    timeline = {name: index for index, name in enumerate(names)}
    seeds = []
    # COLMAP encodes a pair of image IDs as min_id * (2**31 - 1) + max_id.
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        images = {i: name for i, name in db.execute("SELECT image_id, name FROM images") if name in timeline}
        camera = db.execute("SELECT width, height, params FROM cameras LIMIT 1").fetchone()
        if camera is None or len(images) < 3:
            return seeds
        width, height, params = camera
        # The extractor uses one shared, centered camera with a single initial
        # focal length and zero initial distortion for all supported lens models.
        focal = np.frombuffer(params, dtype="<f8")[0]
        intrinsic = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        size = np.array([width, height])
        candidates = []
        for pair, count in db.execute(
            "SELECT pair_id, rows FROM two_view_geometries WHERE config IN (2, 3) AND rows >= 100"
        ):
            i, j = divmod(pair, 2**31 - 1)
            if i in images and j in images:
                start, end = sorted((timeline[images[i]], timeline[images[j]]))
                if end - start >= 2:
                    candidates.append((end - start, count, start, end, pair, i, j))

        # Prefer long baselines with many verified matches. Sample distinct
        # portions of the shot if the first candidate is planar or ambiguous.
        tried = []
        spacing = max(2, len(names) // 10)
        for _, count, start, end, pair, i, j in sorted(candidates, key=lambda c: (-c[0], -c[1], c[2])):
            if any(abs(start - a) < spacing and abs(end - b) < spacing for a, b in tried):
                continue
            if len(tried) == 14:
                break
            check_cancel()
            tried.append((start, end))
            blob, = db.execute("SELECT data FROM two_view_geometries WHERE pair_id=?", (pair,)).fetchone()
            matches = np.frombuffer(blob, dtype="<u4").reshape(-1, 2)
            sample = matches[np.linspace(0, count - 1, min(count, 1200), dtype=int)]
            points = []
            for image_id, indices in zip((i, j), sample.T):
                cols, blob = db.execute("SELECT cols, data FROM keypoints WHERE image_id=?", (image_id,)).fetchone()
                xy = np.frombuffer(blob, dtype="<f4").reshape(-1, cols)[indices, :2]
                points.append(xy.astype(np.float64))
            if _has_forward_parallax(*points, intrinsic, size):
                seeds.append(((i, j), (images[i], images[j])))
                if len(seeds) == limit:
                    break
    return seeds


def forward_keyframes(names, pair_names):
    first, last = sorted(names.index(name) for name in pair_names)
    stride = 1
    # Sequential matching already connects power-of-two offsets. Keep the
    # seed on that same grid and enough keyframes for a stable shared lens.
    while stride < 32 and stride * 16 < len(names) and stride * 2 <= last - first:
        stride *= 2
    return sorted({*range(first % stride, len(names), stride), first, last})


def write_registration_pairs(path, names, keyframes, *, match_keyframes=False):
    key_set = set(keyframes)
    with path.open("w", encoding="utf-8") as output:
        for i, name in enumerate(names):
            if i in key_set:
                continue
            right = min(max(1, bisect_left(keyframes, i)), len(keyframes) - 1)
            for key in keyframes[right - 1:right + 1]:
                output.write(f"{name} {names[key]}\n")
        if match_keyframes:
            # The sparse baseline can exceed the temporally adjacent pairs in the dense database.
            for i, key in enumerate(keyframes):
                for offset in (1, 2, 3, 4, 8):
                    if i + offset < len(keyframes):
                        output.write(f"{names[key]} {names[keyframes[i + offset]]}\n")


def write_seed_poses(model: Path, destination: Path, database: Path) -> set[str]:
    """Keep measured camera poses, remapping IDs by name and dropping low-resolution SIFT indices."""
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        targets = {name: (i, camera) for i, camera, name in db.execute(
            "SELECT image_id, camera_id, name FROM images"
        )}
    destination.mkdir()
    matched = set()
    camera_ids = {}
    with (
        (model / "images.txt").open(encoding="utf-8") as source,
        (destination / "images.txt").open("w", encoding="utf-8") as images,
    ):
        for line in source:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = line.strip().split(maxsplit=9)
            next(source, None)  # Feature indices belong to the sparse seed's own database.
            name = row[9]
            if name in targets:
                image_id, camera_id = targets[name]
                camera_ids[row[8]] = str(camera_id)
                row[0], row[8] = str(image_id), str(camera_id)
                images.write(" ".join(row) + "\n\n")
                matched.add(name)
    with (
        (model / "cameras.txt").open(encoding="utf-8") as source,
        (destination / "cameras.txt").open("w", encoding="utf-8") as cameras,
    ):
        for line in source:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            camera_id, calibration = line.strip().split(maxsplit=1)
            if camera_id in camera_ids:
                cameras.write(f"{camera_ids[camera_id]} {calibration}\n")
    (destination / "points3D.txt").write_text("", encoding="utf-8")
    return matched
