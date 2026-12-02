"""Render standard Gaussian PLY files in the isolated gsplat CUDA runtime."""

from __future__ import annotations

import json
from math import isqrt
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys
import time

import numpy as np


def _read_cloud(path):
    from plyfile import PlyData, PlyParseError

    if not path.is_file():
        raise FileNotFoundError("Файл сплат-сцены не найден.")
    try:
        vertices = PlyData.read(str(path))["vertex"].data
    except KeyError as exc:
        raise ValueError("В PLY отсутствуют атрибуты Gaussian Splats.") from exc
    except PlyParseError as exc:
        raise ValueError("Не удалось прочитать сплат-сцену.") from exc

    xyz_fields = ("x", "y", "z")
    scale_fields = tuple(f"scale_{axis}" for axis in range(3))
    quat_fields = tuple(f"rot_{axis}" for axis in range(4))
    dc_fields = tuple(f"f_dc_{channel}" for channel in range(3))
    fields = set(vertices.dtype.names)
    rest_count = sum(name.startswith("f_rest_") for name in fields)
    coeffs = isqrt(rest_count // 3 + 1)
    rest_fields = tuple(f"f_rest_{coefficient}" for coefficient in range(rest_count))
    required = {*xyz_fields, *scale_fields, *quat_fields, *dc_fields, *rest_fields, "opacity"}
    if rest_count != 3 * (coeffs**2 - 1) or coeffs > 5 or not required <= fields:
        raise ValueError("В PLY отсутствуют атрибуты Gaussian Splats.")
    if any(vertices.dtype[name].kind not in "fiu" for name in required):
        raise ValueError("В PLY отсутствуют атрибуты Gaussian Splats.")

    def columns(names):
        return np.column_stack([vertices[name] for name in names]).astype(np.float32, copy=False)

    means = columns(xyz_fields)
    quats = columns(quat_fields)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scales = np.exp(columns(scale_fields))
        rotation_lengths = np.linalg.norm(quats, axis=1)
    opacities = vertices["opacity"].astype(np.float32, copy=True)
    sh = np.empty((len(vertices), coeffs**2, 3), dtype=np.float32)
    sh[:, 0] = columns(dc_fields)
    # Gaussian PLY stores consecutive SH coefficients for each RGB channel.
    for index, key in enumerate(rest_fields):
        channel, offset = divmod(index, coeffs**2 - 1)
        sh[:, offset + 1, channel] = vertices[key]
    valid = (np.isfinite(means).all(axis=1) & np.isfinite(scales).all(axis=1) & (scales > 0).all(axis=1)
             & np.isfinite(rotation_lengths) & (rotation_lengths > 1e-12) & np.isfinite(opacities)
             & np.isfinite(sh).all(axis=(1, 2)))
    if not valid.any():
        raise ValueError("В PLY отсутствуют конечные координаты.")
    if not valid.all():
        means, quats, scales, opacities, sh = (values[valid] for values in (means, quats, scales, opacities, sh))
    return means, quats, scales, opacities, sh, coeffs - 1, valid


def splat_metadata(path):
    for sidecar in (path.with_suffix(".json"), path.with_name("geometry.json")):
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if sidecar.name == "geometry.json":
                if metadata.get("artifacts", {}).get("splats") != path.name:
                    continue
                metadata = metadata.get("splats", {})
            if isinstance(metadata, dict):
                return metadata
        except (OSError, ValueError, AttributeError):
            continue
    return {}


class GsplatRenderer:
    def __init__(self, path, *, device=0, representation=None, feature_file=None):
        import torch
        from gsplat import rasterization, rasterization_2dgs

        if not torch.cuda.is_available():
            raise RuntimeError("Для просмотра нужен CUDA-совместимый GPU.")
        torch.cuda.set_device(device)
        means, quats, scales, opacities, sh, self.degree, valid = _read_cloud(path)
        self.count = len(means)
        metadata = splat_metadata(path)
        self.mode = "antialiased" if metadata.get("rasterize_mode") == "antialiased" else "classic"
        self.surface = (representation or metadata.get("representation")) == "2dgs"
        stride = max(1, self.count // 16384)
        sample, radii = means[::stride], 2 * scales[::stride].max(axis=1, keepdims=True).astype(np.float64)
        self.bounds = [np.percentile(sample - radii, 3, axis=0).tolist(),
                       np.percentile(sample + radii, 97, axis=0).tolist()]
        self.torch = torch
        self.rasterization, self.rasterization_2dgs = rasterization, rasterization_2dgs
        self.means, self.quats, self.scales, opacity_logits, self.colors = (
            self._tensor(values) for values in (means, quats, scales, opacities, sh)
        )
        self.quats = torch.nn.functional.normalize(self.quats, dim=1)
        self.opacities = opacity_logits.sigmoid()
        self.features = None
        if feature_file is not None:
            with np.load(feature_file, allow_pickle=False) as data:
                values = data["features"]
            if (values.ndim != 2 or values.shape[0] != len(valid) or not 1 <= values.shape[1] <= 32
                    or not np.isfinite(values).all()):
                raise ValueError("Features must have one finite row per PLY vertex and 1–32 channels.")
            self.features = self._tensor(values if valid.all() else values[valid])

    def _tensor(self, values):
        return self.torch.as_tensor(values, dtype=self.torch.float32, device="cuda")

    def _rasterize(self, width, height, matrix, view, near, far, *, depth, scale=1., orthographic=False,
                   features=False):
        colors = self.features if features else self.colors
        scales = self.scales if scale == 1 else self.scales * scale
        kwargs = dict(near_plane=near, far_plane=far, sh_degree=None if features else self.degree,
                      render_mode="RGB+ED" if depth else "RGB")
        if self.surface and not orthographic:
            # The pinned 2DGS implementation expects explicitly batched N-D colors
            # when rendering attributes without spherical harmonics.
            image, alpha, normal, _, _, median, _ = self.rasterization_2dgs(
                self.means, self.quats, scales, self.opacities, colors[None] if features else colors,
                view[None], matrix[None], width, height, packed=False, **kwargs,
            )
            return image[0], alpha[0], normal[0], median[0, ..., 0]
        image, alpha, _ = self.rasterization(
            self.means, self.quats, scales, self.opacities, colors, view[None], matrix[None],
            width, height, packed=True, camera_model="ortho" if orthographic else "pinhole",
            rasterize_mode=self.mode, **kwargs,
        )
        return image[0], alpha[0], None, None

    def _depth(self, image, alpha, median, near, far):
        z = image[..., 3]
        if median is not None:
            choose = self.torch.isfinite(median) & (median > near) & (median < far) & (alpha >= .5)
            z = self.torch.where(choose, median, z)
        valid = self.torch.isfinite(z) & (z > near) & (z < far) & (alpha >= .25)
        return z, valid

    def render(self, width, height, matrix, extrinsic, near, far, *, orthographic=False,
               scale=1., background=0, depth=False):
        torch = self.torch
        with torch.inference_mode():
            image, alpha, _, median = self._rasterize(
                width, height, self._tensor(matrix), self._tensor(extrinsic), near, far,
                orthographic=orthographic, scale=scale, depth=depth,
            )
            rgb = image[..., :3]
            # The Windows wheel rejects background tensors in packed mode.
            if background:
                rgb.add_((1 - alpha) * (background / 255.))
            rgb = rgb.clamp_(0, 1).mul_(255).round_().to(torch.uint8).cpu().numpy()
            if not depth:
                return rgb
            # Low-coverage pixels do not have a reliable surface for pose matching.
            z, valid = self._depth(image, alpha[..., 0], median, near, far)
            return rgb, z.masked_fill(~valid, float("nan")).cpu().numpy()

    def render_passes(self, width, height, matrix, extrinsic, near, far, *, float_rgb=False):
        torch = self.torch
        view = self._tensor(extrinsic)
        tile = 768
        buffers = {
            "rgb": np.empty((height, width, 3), np.float16 if float_rgb else np.uint8),
            "depth": np.empty((height, width), np.float32),
            "alpha": np.empty((height, width), np.float32),
        }
        if self.surface:
            buffers["normal"] = np.empty((height, width, 3), np.float32)
        if self.features is not None:
            buffers["features"] = np.empty((height, width, self.features.shape[-1]), np.float32)

        def render_tiles(side):
            for y in range(0, height, side):
                for x in range(0, width, side):
                    bottom, right = min(y + side, height), min(x + side, width)
                    cropped = np.asarray(matrix, dtype=np.float32).copy()
                    cropped[:2, 2] -= (x, y)
                    k = self._tensor(cropped)
                    args = (right - x, bottom - y, k, view, near, far)
                    image, alpha, normal, median = self._rasterize(*args, depth=True)
                    z, valid = self._depth(image, alpha[..., 0], median, near, far)
                    color = (image[..., :3] / alpha.clamp_min(1e-6)).clamp_(0, 1)
                    rgb = color.half() if float_rgb else color.mul_(255).round_().to(torch.uint8)
                    region = np.s_[y:bottom, x:right]
                    buffers["rgb"][region] = rgb.cpu().numpy()
                    buffers["alpha"][region] = alpha[..., 0].cpu().numpy()
                    buffers["depth"][region] = z.masked_fill(~valid, 0.).cpu().numpy()
                    if normal is not None:
                        unit = torch.nn.functional.normalize(normal, dim=-1, eps=1e-8)
                        buffers["normal"][region] = unit.masked_fill(~valid[..., None], 0.).cpu().numpy()
                    if self.features is not None:
                        values, coverage, _, _ = self._rasterize(*args, depth=False, features=True)
                        values = (values / coverage.clamp_min(1e-6)).masked_fill(coverage < 1e-6, 0.)
                        buffers["features"][region] = values.cpu().numpy()

        with torch.inference_mode():
            while True:
                try:
                    render_tiles(tile)
                    return buffers
                except torch.OutOfMemoryError:
                    if tile <= 256:
                        raise
                tile = max(256, tile // 2)
                torch.cuda.empty_cache()


def _reply(**values):
    print("SPLATS_VIEW " + json.dumps(values, ensure_ascii=True), flush=True)


def _viewport(path, buffer_name, width, height):
    renderer = GsplatRenderer(path)
    shared = SharedMemory(name=buffer_name)
    try:
        pixels = np.ndarray((height, width, 3), dtype=np.uint8, buffer=shared.buf)
        _reply(event="ready", count=renderer.count, bounds=renderer.bounds)
        for line in sys.stdin:
            request = json.loads(line)
            pixels[:] = renderer.render(
                width, height, request["matrix"], request["extrinsic"], request["near"], request["far"],
                orthographic=request["orthographic"], scale=request["scale"], background=request["background"],
            )
            _reply(event="frame", serial=request["serial"])
    finally:
        shared.close()


def _batch(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    renderer = GsplatRenderer(Path(manifest["scene"]), representation=manifest.get("representation"))
    frames = manifest["frames"]
    for row, frame in enumerate(frames, 1):
        rgb, depth = renderer.render(
            *frame["size"], frame["camera_matrix"], frame["world_to_camera"], frame["near"], frame["far"], depth=True,
        )
        np.savez(manifest_path.parent / f"{frame['index']}.npz", rgb=rgb, depth=depth)
        if row == 1 or row == len(frames) or row % 10 == 0:
            print(f"gsplat · render {row}/{len(frames)}", flush=True)


def _passes(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    features = Path(manifest["features"]) if manifest.get("features") else None
    renderer = GsplatRenderer(Path(manifest["scene"]), device=manifest["device"],
                             representation=manifest["representation"], feature_file=features)
    for frame, output in pass_jobs(manifest):
        arrays = renderer.render_passes(
            *frame["size"], frame["raster_matrix"], frame["world_to_camera"], frame["near"], frame["far"],
            float_rgb=manifest["float_rgb"],
        )
        save_pass_buffers(output, arrays, manifest.get("depth_only", False))


def pass_jobs(manifest):
    directory = Path(manifest["output"])
    frames = manifest["frames"]
    pending = 3
    for i, frame in enumerate(frames):
        if manifest.get("streaming") and i >= pending:
            oldest = directory / f'{frames[i - pending]["index"]}.npz'
            while oldest.is_file():
                time.sleep(.05)
        yield frame, directory / f'{frame["index"]}.npz'


def save_pass_buffers(output, arrays, depth_only=False):
    temporary = output.with_suffix(".writing")
    if depth_only:
        arrays = {key: arrays[key] for key in ("depth", "alpha")}
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(output)


def _devices():
    import torch

    from gsplat import rasterization

    devices = []
    for index in range(torch.cuda.device_count()):
        try:
            with torch.cuda.device(index):
                xyz = torch.tensor([[0., 0., 2.]], device="cuda")
                rotation = torch.tensor([[1., 0., 0., 0.]], device="cuda")
                k = torch.tensor([[[20., 0., 8.], [0., 20., 8.], [0., 0., 1.]]], device="cuda")
                image, _, _ = rasterization(
                    xyz, rotation, torch.full_like(xyz, .1), torch.tensor([.8], device="cuda"),
                    torch.ones_like(xyz), torch.eye(4, device="cuda")[None], k, 16, 16,
                )
                if image.max().item() > 0:
                    devices.append({"index": index, "name": torch.cuda.get_device_name(index)})
        except (RuntimeError, OSError) as exc:
            print(f"CUDA {index}: {exc}", flush=True)
    print(json.dumps(devices), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "viewport":
        try:
            _, _, asset, buffer, w, h = sys.argv
            _viewport(Path(asset), buffer, int(w), int(h))
        except Exception as exc:
            _reply(event="error", message=str(exc) or type(exc).__name__)
            raise
    elif sys.argv[1] == "batch":
        _batch(Path(sys.argv[2]))
    elif sys.argv[1] == "passes":
        _passes(Path(sys.argv[2]))
    elif sys.argv[1] == "devices":
        _devices()
    else:
        raise ValueError("Expected viewport, batch, passes or devices mode")
