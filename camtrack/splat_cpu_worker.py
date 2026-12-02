"""Portable front-to-back rasterizer for standard 3D Gaussian PLY scenes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numba
import numpy as np

from .gsplat_render import _read_cloud, pass_jobs, save_pass_buffers, splat_metadata
from .i18n import Message
from .worker_messages import run_worker


_TILE = 32


def _rotations(quats):
    w, x, y, z = (quats / np.linalg.norm(quats, axis=1, keepdims=True)).T
    result = np.empty((len(quats), 3, 3), dtype=np.float32)
    result[:, 0, :] = np.column_stack((1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)))
    result[:, 1, :] = np.column_stack((2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)))
    result[:, 2, :] = np.column_stack((2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)))
    return result


def _colors(sh, directions):
    # Real spherical harmonics in the order used by Gaussian PLY.
    x, y, z = (directions / np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)).T
    rgb = .5 + .28209479177387814 * sh[:, 0]
    if sh.shape[1] > 1:
        linear = (-.4886025119029199 * y, .4886025119029199 * z, -.4886025119029199 * x)
        for i, weight in enumerate(linear, 1):
            rgb += weight[:, None] * sh[:, i]
    if sh.shape[1] > 4:
        xx, yy, zz = x*x, y*y, z*z
        xy, yz, xz = x*y, y*z, x*z
        quadratic = (1.0925484305920792 * xy, -1.0925484305920792 * yz, .31539156525252005 * (2*zz - xx - yy),
                     -1.0925484305920792 * xz, .5462742152960396 * (xx - yy))
        for i, weight in enumerate(quadratic, 4):
            rgb += weight[:, None] * sh[:, i]
    if sh.shape[1] > 9:
        cubic = (-.5900435899266435 * y * (3*xx - yy), 2.890611442640554 * xy * z,
                 -.4570457994644658 * y * (4*zz - xx - yy), .3731763325901154 * z * (2*zz - 3*xx - 3*yy),
                 -.4570457994644658 * x * (4*zz - xx - yy), 1.445305721320277 * z * (xx - yy),
                 -.5900435899266435 * x * (xx - 3*yy))
        for i, weight in enumerate(cubic, 9):
            rgb += weight[:, None] * sh[:, i]
    if sh.shape[1] > 16:
        quartic = (2.5033429417967046 * xy * (xx - yy), -1.7701307697799304 * yz * (3*xx - yy),
                   .9461746957575601 * xy * (7*zz - 1), -.6690465435572892 * yz * (7*zz - 3),
                   .10578554691520431 * (zz * (35*zz - 30) + 3), -.6690465435572892 * xz * (7*zz - 3),
                   .47308734787878004 * (xx - yy) * (7*zz - 1), -1.7701307697799304 * xz * (xx - 3*yy),
                   .6258357354491761 * (xx*(xx - 3*yy) - yy*(3*xx - yy)))
        for i, weight in enumerate(quartic, 16):
            rgb += weight[:, None] * sh[:, i]
    return np.maximum(rgb, 0.)


@numba.njit(cache=True)
def _bin_splats(bbox, columns, rows):
    counts = np.zeros(columns * rows, dtype=np.int64)
    for left, top, right, bottom in bbox:
        for y in range(top // _TILE, (bottom - 1) // _TILE + 1):
            for x in range(left // _TILE, (right - 1) // _TILE + 1):
                counts[y * columns + x] += 1
    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    offsets[1:] = counts.cumsum()
    if offsets[-1] > 32_000_000:
        raise ValueError("Too many overlapping splats for the CPU rasterizer. Reduce render resolution.")
    ids = np.empty(offsets[-1], dtype=np.int32)
    cursor = offsets[:-1].copy()
    for index, (left, top, right, bottom) in enumerate(bbox):
        for y in range(top // _TILE, (bottom - 1) // _TILE + 1):
            for x in range(left // _TILE, (right - 1) // _TILE + 1):
                tile = y * columns + x
                ids[cursor[tile]] = index
                cursor[tile] += 1
    return offsets, ids


@numba.njit(cache=True, parallel=True)
def _composite(width, height, bbox, conics, centers, depths, opacity, colors, features):
    columns, rows = (width + _TILE - 1) // _TILE, (height + _TILE - 1) // _TILE
    offsets, ids = _bin_splats(bbox, columns, rows)
    transmittance = np.ones((height, width), dtype=np.float32)
    depth = np.zeros((height, width), dtype=np.float32)
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    attributes = np.zeros((height, width, features.shape[1]), dtype=np.float32)
    for tile in numba.prange(columns * rows):
        x0, y0 = (tile % columns) * _TILE, (tile // columns) * _TILE
        for gaussian in ids[offsets[tile]:offsets[tile + 1]]:
            left, top, right, bottom = bbox[gaussian]
            cx, cy = centers[gaussian]
            a, b, c = conics[gaussian]
            for y in range(max(top, y0), min(bottom, y0 + _TILE)):
                dy = y + .5 - cy
                for x in range(max(left, x0), min(right, x0 + _TILE)):
                    remaining = transmittance[y, x]
                    if remaining <= 1e-4:
                        continue
                    dx = x + .5 - cx
                    power = .5 * (a * dx * dx + 2 * b * dx * dy + c * dy * dy)
                    alpha = min(.999, opacity[gaussian] * np.exp(-power))
                    if alpha < 1. / 255.:
                        continue
                    weight = remaining * alpha
                    transmittance[y, x] = remaining * (1 - alpha)
                    depth[y, x] += weight * depths[gaussian]
                    for channel in range(3):
                        rgb[y, x, channel] += weight * colors[gaussian, channel]
                    for channel in range(features.shape[1]):
                        attributes[y, x, channel] += weight * features[gaussian, channel]
    return rgb, depth, 1 - transmittance, attributes


class CpuSplats:
    def __init__(self, scene, feature_file=None):
        self.means, quats, scales, logits, self.sh, _, valid = _read_cloud(scene)
        self.shapes = _rotations(quats) * scales[:, None, :]
        self.opacity = 1. / (1. + np.exp(-np.clip(logits, -80., 80.)))
        self.antialiased = splat_metadata(scene).get("rasterize_mode") == "antialiased"
        self.features = np.empty((len(self.means), 0), dtype=np.float32)
        if feature_file:
            with np.load(feature_file, allow_pickle=False) as data:
                self.features = np.asarray(data["features"][valid], dtype=np.float32, order="C")

    def render(self, frame, float_rgb):
        width, height = frame["size"]
        k = np.asarray(frame["raster_matrix"], dtype=np.float32)
        view = np.asarray(frame["world_to_camera"], dtype=np.float32)
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        camera_points = self.means @ view[:3, :3].T + view[:3, 3]
        z = camera_points[:, 2]
        indices = np.flatnonzero((z > frame["near"]) & (z < frame["far"]) & (self.opacity >= 1. / 255.))
        indices = indices[np.argsort(z[indices], kind="stable")]
        x, y, z = camera_points[indices].T
        centers = np.column_stack((fx * x / z + cx, fy * y / z + cy))
        axes = view[:3, :3] @ self.shapes[indices]
        u = fx / z[:, None] * (axes[:, 0] - (x/z)[:, None] * axes[:, 2])
        v = fy / z[:, None] * (axes[:, 1] - (y/z)[:, None] * axes[:, 2])
        uu, uv, vv = (u*u).sum(axis=1), (u*v).sum(axis=1), (v*v).sum(axis=1)
        a, b, c = uu + .3, uv, vv + .3
        determinant = a*c - b*b
        opacity = self.opacity[indices]
        if self.antialiased:
            opacity *= np.sqrt(np.maximum(uu*vv - uv*uv, 0.) / np.maximum(determinant, 1e-20))
        # Use the same opacity cutoff as the compositor to bound each ellipse.
        stretch = np.sqrt(np.maximum(0., 2 * np.log(np.maximum(1., opacity * 255.))))
        radius = stretch[:, None] * np.sqrt(np.column_stack((a, c)))
        lo = np.floor(centers - radius)
        hi = np.ceil(centers + radius)
        visible = ((hi > 0) & (lo < (width, height))).all(axis=1)
        visible &= (determinant > 0) & np.isfinite(hi).all(axis=1) & np.isfinite(lo).all(axis=1)
        bbox = np.column_stack((lo[visible].clip((0, 0), (width, height)),
                                hi[visible].clip((0, 0), (width, height)))).astype(np.int32)
        visible_indices = indices[visible]
        camera_origin = -view[:3, 3] @ view[:3, :3]
        colors = _colors(self.sh[visible_indices], self.means[visible_indices] - camera_origin)
        conics = np.column_stack((c[visible], -b[visible], a[visible])) / determinant[visible, None]
        rgb, depth, alpha, attributes = _composite(
            width, height, bbox, conics, centers[visible], z[visible], opacity[visible],
            colors, self.features[visible_indices],
        )
        np.divide(depth, alpha, out=depth, where=alpha >= .25)
        depth[alpha < .25] = 0.
        denominator = np.maximum(alpha[..., None], 1e-6)
        rgb /= denominator
        rgb.clip(0., 1., out=rgb)
        result = {"rgb": rgb.astype(np.float16) if float_rgb else np.rint(255 * rgb).astype(np.uint8),
                  "depth": depth, "alpha": alpha}
        if attributes.shape[-1]:
            result["features"] = attributes / denominator
        return result


def _render(request):
    manifest = json.loads(request.read_text(encoding="utf-8"))
    if manifest.get("representation") == "2dgs":
        raise ValueError(Message("Режим 2DGS требует движок gsplat и NVIDIA с CUDA."))
    numba.set_num_threads(min(8, numba.config.NUMBA_NUM_THREADS, os.cpu_count() or 1))
    renderer = CpuSplats(Path(manifest["scene"]), manifest.get("features"))
    for frame, output in pass_jobs(manifest):
        arrays = renderer.render(frame, manifest["float_rgb"])
        save_pass_buffers(output, arrays, manifest.get("depth_only", False))


if __name__ == "__main__":
    run_worker(_render, Path(sys.argv[1]))
