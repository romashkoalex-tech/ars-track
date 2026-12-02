"""Camera navigation and depth-tested drawing for the embedded reconstruction view."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .splats import _cv_camera


BACKGROUND = 27
POINT_SHAPES = ("circle", "square", "diamond")
SPARSE_DISPLAY_LIMIT = 300_000


@dataclass
class SparseScene:
    xyz: np.ndarray
    colors: np.ndarray
    total: int
    pose: np.ndarray | None
    pivot: np.ndarray
    radius: float
    distance: float
    # Lens and image size of the initial view, in pixel-center coordinates.
    lens: np.ndarray
    image_size: tuple[int, int]
    splat_resolution: int
    bounds_center: np.ndarray | None = None


def prepare_scene(solution: dict, ply: Path | None = None) -> SparseScene:
    points = solution.get("points", ())
    total = len(points)
    selected = points
    if total > SPARSE_DISPLAY_LIMIT:
        selected = [points[i] for i in np.linspace(0, total - 1, SPARSE_DISPLAY_LIMIT, dtype=int)]
    xyz = np.asarray([p["xyz"] for p in selected], dtype=np.float32).reshape(-1, 3)
    colors = np.asarray([p.get("rgb", (190, 190, 190)) for p in selected], dtype=np.uint8).reshape(-1, 3)
    valid = np.isfinite(xyz).all(axis=1)
    xyz, colors = xyz[valid], colors[valid]
    sample = xyz[::max(1, len(xyz) // 16384)]
    if len(sample):
        lower, upper = np.percentile(sample, (3, 97), axis=0)
        pivot = (lower + upper) / 2
        radius = max(float(np.linalg.norm(upper - lower) / 2), 1e-4)
    else:
        pivot = np.zeros(3)
        radius = 1.
    bounds_center = pivot.copy()
    distance = radius * 2.8
    width, height = solution.get("image_size", (1280, 720))
    width, height = max(1, int(width)), max(1, int(height))
    lens = np.array([[height, 0, (width - 1) / 2], [0, height, (height - 1) / 2], [0, 0, 1.]])
    pose = None
    cameras = solution.get("cameras", {})
    for frame in solution.get("frames", ()):
        transform = frame.get("world_from_camera")
        if transform is None:
            continue
        pose = np.asarray(transform, dtype=np.float64)
        camera = cameras.get(str(frame.get("camera_id")), cameras.get(frame.get("camera_id")))
        if camera is not None:
            lens, _, _ = _cv_camera(camera)
            width, height = int(camera["width"]), int(camera["height"])
        if len(sample):
            local = (sample - pose[:3, 3]) @ pose[:3, :3]
            in_front = local[:, 2] > 0
            # Anchor the orbit to the visible scene even when other rooms dominate the cloud.
            z = np.maximum(local[:, 2], 1e-12)
            visible = (in_front & (np.abs(local[:, 0] / z) < width / (2 * lens[0, 0]))
                       & (np.abs(local[:, 1] / z) < height / (2 * lens[1, 1])))
            depths = local[visible if visible.any() else in_front, 2]
            if depths.size:
                distance = max(float(np.median(depths)), radius * .0001)
        pivot = pose[:3, 3] + distance * pose[:3, 2]
        break
    splat_resolution = 960
    if ply is not None:
        try:
            with ply.with_suffix(".json").open("rb") as stream:
                info = json.loads(stream.read(128 * 1024))
            if isinstance(info, dict) and isinstance(info.get("resolution_limit"), int):
                splat_resolution = max(64, info["resolution_limit"])
        except (OSError, ValueError):
            pass  # A standalone Gaussian PLY does not need Brush metadata.
    if pose is not None:
        splat_resolution = min(splat_resolution, max(width, height))
    return SparseScene(xyz, colors, total, pose, pivot, radius, distance, lens, (width, height), splat_resolution, bounds_center)


@dataclass
class ViewProjection:
    matrix: np.ndarray
    extrinsic: np.ndarray
    near: float
    far: float
    size: tuple[int, int]
    orthographic: bool = False
    shot_index: int | None = None
    lens: ShotLens | None = None
    frame_size: tuple[int, int] | None = None

    @property
    def render_matrix(self):
        return self.lens.raster_matrix if self.lens is not None else self.matrix

    def project(self, xyz):
        local = xyz @ self.extrinsic[:3, :3].T + self.extrinsic[:3, 3]
        visible = (local[:, 2] >= self.near) & (local[:, 2] <= self.far)
        if self.lens is not None and self.lens.maps is not None:
            points = local.astype(np.float64).reshape(-1, 1, 3)
            projector = cv2.fisheye.projectPoints if self.lens.fisheye else cv2.projectPoints
            image, _ = projector(points, np.zeros(3), np.zeros(3), self.matrix, self.lens.distortion)
            return image.reshape(-1, 2), visible
        xy = local[:, :2]
        if not self.orthographic:
            xy = xy / np.maximum(self.near, local[:, 2:])
        return xy * self.matrix.diagonal()[:2] + self.matrix[:2, 2], visible


ORTHO_AXES = {
    "top": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]),
    "front": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
    "right": np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]),
}


class OrthoView:
    def __init__(self, name):
        self.name = name
        self.reset()

    def reset(self):
        self.pan = np.zeros(2)
        self.zoom_factor = 1.

    def zoom(self, steps):
        self.zoom_factor = float(np.clip(self.zoom_factor * math.exp(.18 * np.clip(steps, -30, 30)), .001, 10000))

    def drag(self, dx, dy, canvas, radius):
        self.pan -= np.array([dx, dy]) * (2.1 * radius / (min(canvas) * self.zoom_factor))

    def projection(self, scene, basis, canvas, size):
        axes = ORTHO_AXES[self.name] @ basis
        focus = scene.bounds_center if scene.bounds_center is not None else scene.pivot
        center = focus + self.pan @ axes[:2]
        span = max(1e-6, 40 * scene.radius)
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = axes
        extrinsic[:3, 3] = -axes @ center + (0, 0, span)
        pixels_per_unit = min(canvas) * self.zoom_factor / (2.1 * scene.radius)
        w, h = size
        matrix = np.array([[pixels_per_unit * w / canvas[0], 0, (w-1)/2],
                           [0, pixels_per_unit * h / canvas[1], (h-1)/2], [0, 0, 1.]])
        return ViewProjection(matrix, extrinsic, span * .00001, 2 * span, size, True)


@dataclass
class ShotLens:
    matrix: np.ndarray
    raster_matrix: np.ndarray
    distortion: np.ndarray
    fisheye: bool
    rect: tuple[int, int, int, int]
    maps: tuple[np.ndarray, np.ndarray] | None
    _warp_key: bytes | None = None
    _warped_maps: tuple[np.ndarray, np.ndarray] | None = None

    def apply(self, source, background, warp=None):
        x, y, right, bottom = self.rect
        height, width = source.shape[:2]
        maps = self.maps
        if warp is not None:
            if maps is None:
                source = cv2.warpAffine(source, warp, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderValue=(background,) * 3)
            else:
                # The native renderer's corrective roll is constant for this lens.
                # Compose its inverse-sampling maps once and interpolate RGB only once per frame.
                key = warp.tobytes()
                if key != self._warp_key:
                    coords = cv2.convertMaps(*maps, cv2.CV_32FC2)[0]
                    self._warped_maps = cv2.convertMaps(cv2.transform(coords, warp), None, cv2.CV_16SC2)
                    self._warp_key = key
                maps = self._warped_maps
        full = (x, y, right, bottom) == (0, 0, width, height)
        if maps is not None:
            region = cv2.remap(source, *maps, cv2.INTER_LINEAR, borderValue=(background,) * 3)
        else:
            region = source[y:bottom, x:right]
        if full:
            return region
        image = np.full_like(source, background)
        image[y:bottom, x:right] = region
        return image


@lru_cache(maxsize=4)
def _shot_lens(model, params, ref_w, ref_h, canvas, size):
    k, distortion, fisheye = _cv_camera({"model": model, "params": params})
    w, h = canvas
    fit = min(w / ref_w, h / ref_h)
    shift = np.array([(w - ref_w * fit) / 2, (h - ref_h * fit) / 2])
    matrix = k.copy()
    for axis in range(2):
        ratio = size[axis] / canvas[axis]
        matrix[axis, axis] *= fit * ratio
        matrix[axis, 2] = ((k[axis, 2] + .5) * fit + shift[axis]) * ratio - .5
    left = shift * (np.asarray(size) / canvas)
    right = np.asarray(size) - left
    x0, y0 = np.maximum(0, np.ceil(left - .5)).astype(int)
    x1, y1 = np.minimum(size, np.ceil(right - .5)).astype(int)
    rect = (x0, y0, x1, y1)
    if (not fisheye and not np.any(distortion)) or not (x1 > x0 and y1 > y0):
        return ShotLens(matrix, matrix, distortion, fisheye, rect, None)
    # Inverse image map for adding back the shot's lens distortion. Compute it
    # once per lens and viewport size, including enough source pixels at the edges.
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    grid = np.stack((xx, yy), axis=-1).reshape(-1, 1, 2)
    if fisheye:
        rays = cv2.fisheye.undistortPoints(grid, matrix, distortion)
    else:
        rays = cv2.undistortPoints(grid, matrix, distortion)
    rays = rays.reshape(y1-y0, x1-x0, 2)
    ideal = rays * matrix.diagonal()[:2] + matrix[:2, 2]
    low, high = ideal.min(axis=(0, 1)), ideal.max(axis=(0, 1))
    scale = min(1., *np.maximum(1, np.asarray(size) - 3) / np.maximum(1, high - low))
    raster = matrix.copy()
    raster[:2] *= scale
    raster[:2, 2] += ((np.asarray(size) - 1) - scale * (high + low)) / 2
    maps = cv2.convertMaps((rays * raster.diagonal()[:2] + raster[:2, 2]).astype(np.float32),
                           None, cv2.CV_16SC2)
    return ShotLens(matrix, raster, distortion, fisheye, rect, maps)


def shot_projection(frame, camera, canvas, size, scene, *, frame_only=False):
    pose = np.asarray(frame["world_from_camera"], dtype=float)
    frame_size = (camera["width"], camera["height"]) if frame_only else None
    lens = _shot_lens(camera["model"], tuple(camera["params"]), camera["width"], camera["height"],
                      frame_size or tuple(canvas), tuple(size))
    extrinsic = np.linalg.inv(pose)
    dist = np.linalg.norm(scene.pivot - pose[:3, 3])
    return ViewProjection(lens.matrix, extrinsic, max(1e-8, scene.radius * .00001), dist + scene.radius * 100,
                          size, shot_index=frame.get("plate_index", frame["index"]), lens=lens, frame_size=frame_size)


class OrbitView:
    def __init__(self, scene: SparseScene) -> None:
        self.scene = scene
        self.pivot = scene.pivot.copy()
        self.distance = scene.distance
        self.yaw = self.pitch = 0.

    def axes(self) -> np.ndarray:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        local = np.array(((cy, sy * sp, sy * cp), (0, cp, -sp), (-sy, cy * sp, cy * cp)))
        return self.scene.pose[:3, :3] @ local if self.scene.pose is not None else local

    def fit_bounds(self, lower: np.ndarray, upper: np.ndarray) -> None:
        size = np.asarray(self.scene.image_size, dtype=float)
        principal = self.scene.lens[:2, 2]
        room = np.minimum(principal, size - 1 - principal)
        if np.any(room <= 0):
            return
        # The reference image fits uniformly inside any canvas. Leave space around the mesh bounds.
        padding = np.minimum(.14 * size, .5 * room)
        corners = np.asarray(tuple(product(*zip(lower, upper))))
        local = (corners - self.pivot) @ self.axes()
        scaled = local[:, :2] * self.scene.lens.diagonal()[:2]
        minimum_depth = np.maximum(scaled / (size - 1 - principal - padding),
                                   -scaled / (principal - padding))
        self.distance = max(self.distance, float((minimum_depth - local[:, 2:]).max()))

    def camera(self, canvas: tuple[int, int], buffer: tuple[int, int]):
        width, height = canvas
        ref_w, ref_h = self.scene.image_size
        fit = min(width / ref_w, height / ref_h)
        lens = self.scene.lens
        sx, sy = buffer[0] / width, buffer[1] / height
        matrix = np.array([
            [sx * fit * lens[0, 0], 0, (buffer[0] - 1) / 2 + sx * fit * (lens[0, 2] - (ref_w - 1) / 2)],
            [0, sy * fit * lens[1, 1], (buffer[1] - 1) / 2 + sy * fit * (lens[1, 2] - (ref_h - 1) / 2)],
            [0, 0, 1],
        ])
        axes = self.axes()
        eye = self.pivot - self.distance * axes[:, 2]
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = axes.T
        world_to_camera[:3, 3] = -(axes.T @ eye)
        near = max(1e-8, min(self.distance, self.scene.radius) * .001)
        far = self.distance + np.linalg.norm(self.pivot - self.scene.pivot) + self.scene.radius * 60
        return matrix, world_to_camera, near, far

    def drag(self, dx: float, dy: float, pan: bool, canvas: tuple[int, int]) -> None:
        if pan:
            matrix, _, _, _ = self.camera(canvas, canvas)
            self.pivot -= self.distance * self.axes() @ (dx / matrix[0, 0], dy / matrix[1, 1], 0)
        else:
            self.yaw -= dx * math.pi / max(120, min(canvas))
            self.pitch = float(np.clip(self.pitch + dy * math.pi / max(120, min(canvas)), -1.565, 1.565))

    def zoom(self, steps: float) -> None:
        self.distance = float(np.clip(self.distance * math.exp(-.18 * np.clip(steps, -30, 30)),
                                      self.scene.radius * 1e-5, self.scene.radius * 1e4))


def gaussian_raster_camera(matrix: np.ndarray, extrinsic: np.ndarray, size: tuple[int, int]):
    """Rotate the sampling axes off the Vulkan shader's horizontal eigenvector singularity."""
    width, height = size
    angle = math.radians(2.17)
    c, s = math.cos(angle), math.sin(angle)
    roll = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1.)))
    transform = matrix @ roll @ np.linalg.inv(matrix)
    corners = np.array(((0, 0, 1), (width - 1, 0, 1), (0, height - 1, 1), (width - 1, height - 1, 1.)))
    samples = (corners @ transform.T)[:, :2]
    low, high = samples.min(axis=0), samples.max(axis=0)
    # Keep every requested pixel and its bilinear filter inside the native image.
    scale = min((width - 3) / (high[0] - low[0]), (height - 3) / (high[1] - low[1]))
    offset = (np.array([width - 1, height - 1]) - scale * (low + high)) / 2
    fit = np.array(((scale, 0, offset[0]), (0, scale, offset[1]), (0, 0, 1.)))
    rotated = extrinsic.copy()
    rotated[:3] = roll @ extrinsic[:3]
    native_lens = fit @ matrix
    # Filament samples pixel centers at half-integers. Qt/OpenCV index the
    # center of the first pixel at zero when applying the returned image map.
    native_lens[:2, 2] += .5
    return native_lens, rotated, (fit @ transform)[:2]


def draw_points(scene: SparseScene, width: int, height: int, matrix: np.ndarray,
                extrinsic: np.ndarray, near: float, far: float, diameter: int, shape: str,
                background: int = BACKGROUND, orthographic: bool = False) -> np.ndarray:
    """Expand the nearest center at each pixel with a shape-specific depth test."""
    if not len(scene.xyz):
        return np.full((height, width, 3), background, dtype=np.uint8)
    local = scene.xyz @ extrinsic[:3, :3].T.astype(np.float32) + extrinsic[:3, 3].astype(np.float32)
    depth = local[:, 2]
    z = 1. if orthographic else np.maximum(depth, near)
    x = local[:, 0] / z * matrix[0, 0] + matrix[0, 2]
    y = local[:, 1] / z * matrix[1, 1] + matrix[1, 2]
    diameter = max(1, diameter)
    pad = diameter // 2 + 1
    valid = np.flatnonzero((depth > near) & (depth < far) &
                           (x >= -pad) & (x < width + pad - 1) & (y >= -pad) & (y < height + pad - 1))
    ordered = valid[np.argsort(depth[valid])[::-1]]
    ranks = np.zeros((height + pad * 2, width + pad * 2), dtype=np.float32)
    row = np.rint(y[ordered]).astype(int) + pad
    col = np.rint(x[ordered]).astype(int) + pad
    # The nearest point has the highest rank, including centers sharing a pixel.
    np.maximum.at(ranks, (row, col), np.arange(1, 1 + len(ordered), dtype=np.float32))
    if diameter > 1:
        yy, xx = np.ogrid[:diameter, :diameter]
        yy, xx = np.abs(yy - (diameter - 1) / 2), np.abs(xx - (diameter - 1) / 2)
        if shape == "diamond":
            mask = (xx + yy <= diameter / 2)
        elif shape == "circle":
            mask = (xx * xx + yy * yy <= (diameter / 2) ** 2)
        else:
            mask = np.ones((diameter, diameter), dtype=np.uint8)
        ranks = cv2.dilate(ranks, mask.astype(np.uint8))
    palette = np.empty((len(ordered) + 1, 3), dtype=np.uint8)
    palette[0] = background
    palette[1:] = scene.colors[ordered]
    return palette[ranks[pad:pad + height, pad:pad + width].astype(np.int32)]
