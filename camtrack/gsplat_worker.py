"""Train a Gaussian scene in the isolated PyTorch and gsplat runtime."""

from __future__ import annotations

import json
import math
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import gsplat
import numpy as np
import torch
import torch.nn.functional as F
from gsplat.strategy import DefaultStrategy

from .i18n import Message
from .worker_messages import run_worker


_MIB = 1024**2
_SH_DC = 0.28209479177387814
_RASTERIZE_MODE = "antialiased"
_PLY_SURFACE_THICKNESS = .01
_SKY_ALPHA_WEIGHT = .5
_OUT_OF_MEMORY = "gsplat не хватило видеопамяти. Уменьшите размер обучения или лимит гауссиан."


@dataclass(frozen=True)
class Quality:
    sh_degree: int
    absgrad: bool
    grow_gradient: float


_QUALITY = {
    "preview": Quality(1, False, .0002),
    "detailed": Quality(3, True, .0005),
    "custom": Quality(3, True, .0005),
}


class CappedStrategy(DefaultStrategy):
    """Rank the gsplat split/duplicate candidates before allocating new splats."""

    def __init__(self, initial_splats: int, max_splats: int, steps: int, quality: Quality, *, surface=False):
        super().__init__(
            # The 2DGS kernel exposes signed gradients for `gradient_2dgs`.
            absgrad=quality.absgrad and not surface,
            grow_grad2d=.0002 if surface else quality.grow_gradient,
            key_for_gradient="gradient_2dgs" if surface else "means2d",
            refine_start_iter=min(400, max(1, steps // 12)),
            refine_stop_iter=max(2, steps * 4 // 5),
            refine_every=min(100, max(2, steps // 16)),
            refine_scale2d_stop_iter=0,
            reset_every=3000,
        )
        self.initial_splats = initial_splats
        self.max_splats = max_splats

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        # Reserve some capacity while the coarse solution settles, then allow
        # aggressively growing high-detail regions through the native-resolution phase.
        duration = max(1, int(.85 * (self.refine_stop_iter - self.refine_start_iter)))
        fraction = min(1, (step - self.refine_start_iter) / duration)
        ceiling = (self.max_splats if fraction == 1 else
                   int(self.initial_splats * (self.max_splats / self.initial_splats)**fraction))
        room = ceiling - len(params["means"])
        if room <= 0:
            return 0, 0
        if room < len(params["means"]):
            # Each split replaces one splat with two and each duplicate adds one.
            # The pinned strategy only considers gradients for growth here.
            ranking = state["grad2d"] / state["count"].clamp_min(1)
            selected = ranking.topk(room, sorted=False).indices
            budgeted = torch.zeros_like(state["grad2d"])
            budgeted[selected] = state["grad2d"][selected]
            state["grad2d"] = budgeted
        return super()._grow_gs(params, optimizers, state, step)


@dataclass(frozen=True)
class Frame:
    index: int
    plate_index: int
    image: Path
    mask: Path | None
    view: np.ndarray
    intrinsics: np.ndarray
    sky: Path | None = None


class Plates:
    """Cache decoded plates on the CPU within a fixed memory budget."""

    def __init__(self):
        self.cache = OrderedDict()
        self.cache_size = 0

    def get(self, frame: Frame) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        if frame.index in self.cache:
            self.cache.move_to_end(frame.index)
            return self.cache[frame.index][:3]

        rgb = cv2.cvtColor(_read_image(frame.image, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask = None
        if frame.mask is not None:
            mask = _read_image(frame.mask, cv2.IMREAD_GRAYSCALE) > 127
            if mask.shape != rgb.shape[:2] or not mask.any():
                raise ValueError(Message("Некорректная маска кадра обучения gsplat: {0}", frame.plate_index + 1))
        sky = None
        if frame.sky is not None:
            sky = _read_image(frame.sky, cv2.IMREAD_GRAYSCALE) > 127
            if sky.shape != rgb.shape[:2] or mask is None or (sky & mask).any():
                raise ValueError(Message("Некорректная маска неба в кадре обучения · {0}", frame.plate_index + 1))
        size = rgb.nbytes + (mask.nbytes if mask is not None else 0) + (sky.nbytes if sky is not None else 0)
        self.cache[frame.index] = (rgb, mask, sky, size)
        self.cache_size += size
        while self.cache_size > 1024 * _MIB and len(self.cache) > 1:
            self.cache_size -= self.cache.popitem(last=False)[1][3]
        return rgb, mask, sky


def _read_image(path: Path, flags: int) -> np.ndarray:
    pixels = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if pixels is None:
        raise RuntimeError(Message("Не удалось прочитать изображение: {0}", path))
    return pixels


def _load_dataset(directory: Path, limit: int) -> tuple[list[Frame], np.ndarray, np.ndarray, np.ndarray, float]:
    rows = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["frames"]
    with np.load(directory / "initial.npz", allow_pickle=False) as sparse:
        points = np.asarray(sparse["xyz"], dtype=np.float64)
        colors = np.asarray(sparse["rgb"], dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError(Message("Некорректные исходные 3D-точки для обучения gsplat."))
    finite = np.isfinite(points).all(axis=1)
    points, colors = points[finite], colors[finite]
    unique = np.sort(np.unique(points, axis=0, return_index=True)[1])
    if len(unique) < 8:
        raise ValueError(Message("Слишком мало надёжных 3D-точек для инициализации сплатов."))
    selected = unique[np.linspace(0, len(unique) - 1, min(limit, len(unique)), dtype=int)]
    points, colors = points[selected], colors[selected]

    views = np.asarray([row["world_to_camera"] for row in rows], dtype=np.float64)
    intrinsics = np.asarray([row["intrinsics"] for row in rows], dtype=np.float64)
    if (len(rows) < 4 or views.shape != (len(rows), 4, 4) or intrinsics.shape != (len(rows), 3, 3)
            or not np.isfinite(views).all() or not np.isfinite(intrinsics).all()
            or not np.all(intrinsics[:, (0, 1), (0, 1)] > 0)):
        raise ValueError(Message("Некорректная калибровка камер для обучения gsplat."))
    origin = np.median(points, axis=0)
    centers = -np.einsum("nji,nj->ni", views[:, :3, :3], views[:, :3, 3])
    extent = np.linalg.norm(np.concatenate((points, centers)) - origin, axis=1)
    scale = max(1e-12, float(np.quantile(extent, .9)))
    # Improve numerical conditioning while preserving every reprojection. Export reverses
    # this similarity for both the splat centers and the Gaussian axis lengths.
    views[:, :3, 3] = (views[:, :3, :3] @ origin + views[:, :3, 3]) / scale
    frames = [
        Frame(row["index"], row.get("plate_index", row["index"]), directory / row["image"],
              directory / row["mask"] if row.get("mask") else None, view, camera,
              directory / row["sky"] if row.get("sky") else None)
        for row, view, camera in zip(rows, views.astype(np.float32), intrinsics.astype(np.float32))
    ]
    return frames, ((points - origin) / scale).astype(np.float32), colors, origin, scale


def _surface_quaternions(points: np.ndarray, neighbors: np.ndarray, view_center: np.ndarray) -> np.ndarray:
    neighborhood = points[neighbors]
    offsets = neighborhood - neighborhood.mean(axis=1, keepdims=True)
    values, axes = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)
    # Sparse tracks on a line or at a corner offer little evidence about the plane.
    planar = (values[:, 1] > .05 * values[:, 2]) & (values[:, 0] < .3 * values[:, 1])
    normals = np.where(planar[:, None], axes[:, :, 0], view_center - points)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(lengths > 1e-6, normals / lengths.clip(1e-6), (0., 0., 1.))
    normals *= np.where(normals[:, 2:] < 0, -1, 1)
    nx, ny, nz = normals.T
    quats = np.stack((1 + nz, -ny, nx, np.zeros_like(nz)), axis=1)
    return (quats / np.linalg.norm(quats, axis=1, keepdims=True)).astype(np.float32)


def _model(points: np.ndarray, colors: np.ndarray, degree: int, view_center=None):
    flann = cv2.flann_Index(points, {"algorithm": 1, "trees": 4})
    neighbors, squared_distance = flann.knnSearch(points, 4 if view_center is None else min(12, len(points)),
                                                   params={"checks": 32})
    spacing = np.sqrt(squared_distance[:, 1:4].mean(axis=1)).clip(1e-5, .08)
    n = len(points)
    coeff = (torch.as_tensor(colors, device="cuda", dtype=torch.float32) / 255 - .5) / _SH_DC
    log_scales = np.repeat(np.log(spacing)[:, None], 3, axis=1)
    if view_center is None:
        quats = torch.zeros((n, 4), device="cuda")
        quats[:, 0] = 1
    else:
        quats = torch.as_tensor(_surface_quaternions(points, neighbors, view_center), device="cuda")
        # Densification offsets children in all three axes. Keep the third axis thin.
        log_scales[:, 2] += math.log(_PLY_SURFACE_THICKNESS)
    params = torch.nn.ParameterDict({
        "means": torch.as_tensor(points, device="cuda"),
        "scales": torch.as_tensor(log_scales, device="cuda"),
        "quats": quats,
        "opacities": torch.full((n,), math.log(.1 / .9), device="cuda"),
        "sh0": coeff[:, None, :],
        "shN": torch.zeros((n, (degree + 1)**2 - 1, 3), device="cuda"),
    })
    rates = {"means": .00016, "scales": .005, "quats": .001,
             "opacities": .05, "sh0": .0025, "shN": .000125}
    optimizers = {name: torch.optim.Adam([param], lr=rates[name], eps=1e-15, fused=True)
                  for name, param in params.items()}
    return params, optimizers


def _resize(rgb, mask, camera, side, sky=None):
    height, width = rgb.shape[:2]
    factor = min(1, side / max(height, width))
    if factor == 1:
        return rgb, mask, sky, camera
    size = max(1, round(width * factor)), max(1, round(height * factor))
    scaled_camera = camera.copy()
    scaled_camera[0] *= size[0] / width
    scaled_camera[1] *= size[1] / height
    small_rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    if mask is not None:
        coverage = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        valid = coverage > .999
        if not valid.any():
            # Keep a thin valid region while excluding colors from masked pixels.
            valid = coverage > 0
            weighted = cv2.resize(rgb.astype(np.float32) * mask[..., None], size, interpolation=cv2.INTER_AREA)
            small_rgb = np.rint(weighted / np.maximum(coverage[..., None], 1e-6)).clip(0, 255).astype(np.uint8)
        mask = valid
    if sky is not None:
        sky = cv2.resize(sky.astype(np.float32), size, interpolation=cv2.INTER_AREA) > .999
    return small_rgb, mask, sky, scaled_camera


def _crop_camera(camera, x, y):
    offset = camera.copy()
    offset[0, 2] -= x
    offset[1, 2] -= y
    return offset


def _tile_origin(length, side, rng):
    intervals = (length - 1) // side
    if not intervals:
        return 0
    # Sample edge tiles as often as interior tiles, with some arbitrary overlap.
    span = length - side
    if rng.random() < .2:
        return int(rng.integers(span + 1))
    return round(span * int(rng.integers(intervals + 1)) / intervals)


def _training_sample(rgb, mask, camera, side, coarse, rng, sky=None):
    height, width = rgb.shape[:2]
    if coarse:
        return _resize(rgb, mask, camera, side, sky)
    h, w = min(side, height), min(side, width)
    if (h, w) == (height, width):
        return rgb, mask, sky, camera
    x, y = _tile_origin(width, w, rng), _tile_origin(height, h, rng)
    if (mask is not None and not mask[y:y + h, x:x + w].any()
            and (sky is None or not sky[y:y + h, x:x + w].any())):
        pixel = int(rng.choice(np.flatnonzero(mask)))
        y, x = divmod(pixel, width)
        x, y = min(max(0, x - w // 2), width - w), min(max(0, y - h // 2), height - h)
    return (rgb[y:y + h, x:x + w], None if mask is None else mask[y:y + h, x:x + w],
            None if sky is None else sky[y:y + h, x:x + w],
            _crop_camera(camera, x, y))


def _image_loss(predicted, target, mask):
    delta = (predicted - target).abs()
    if mask is None:
        l1 = delta.mean()
    else:
        l1 = (delta * mask[..., None]).sum() / (3 * mask.sum().clamp_min(1))
    if min(predicted.shape[:2]) < 7:
        return l1

    # A local luminance SSIM term complements the full-resolution RGB error. Use
    # only valid pixels in each window, so masked subjects do not leak into training.
    a, b = predicted.mean(dim=-1), target.mean(dim=-1)
    moments = torch.stack((a, b, a.square(), b.square(), a * b))
    if mask is not None:
        moments = torch.cat((moments * mask, mask[None]))
    pooled = F.avg_pool2d(moments[None], 7, stride=4)[0]
    if mask is not None:
        coverage = pooled[-1]
        pooled = pooled[:-1] / coverage.clamp_min(1e-6)
    mean_a, mean_b, square_a, square_b, cross = pooled.unbind()
    var_a = (square_a - mean_a.square()).clamp_min(0)
    var_b = (square_b - mean_b.square()).clamp_min(0)
    covariance = cross - mean_a * mean_b
    similarity = ((2 * mean_a * mean_b + .01**2) * (2 * covariance + .03**2)
                  / ((mean_a.square() + mean_b.square() + .01**2) * (var_a + var_b + .03**2)))
    structure = (1 - similarity.clamp(-1, 1)) / 2
    if mask is not None:
        structure = (structure * coverage).sum() / coverage.sum().clamp_min(1)
    else:
        structure = structure.mean()
    return .8 * l1 + .2 * structure


def _render(params, view, camera, width, height, degree, *, surface=False, absgrad=False, distort=False, normals=False):
    arguments = dict(
        means=params["means"], quats=params["quats"], scales=params["scales"].exp(),
        opacities=params["opacities"].sigmoid(), colors=torch.cat((params["sh0"], params["shN"]), dim=1),
        viewmats=view[None], Ks=torch.as_tensor(camera[None], device="cuda"), width=width, height=height,
        # gsplat 1.5.3 handles SH colors only in the unpacked 2DGS path.
        near_plane=.0001, far_plane=1000, sh_degree=degree, packed=not surface,
    )
    if surface:
        rendered, alpha, surface_normals, depth_normals, distortion, _, info = gsplat.rasterization_2dgs(
            **arguments, render_mode="RGB+ED" if distort or normals else "RGB",
            depth_mode="median", distloss=distort,
        )
        return rendered[..., :3], alpha, info, (surface_normals, depth_normals, distortion)
    rendered, alpha, info = gsplat.rasterization(**arguments, rasterize_mode=_RASTERIZE_MODE, absgrad=absgrad)
    return rendered, alpha, info, None


def _surface_loss(alpha, geometry, weight, *, distort, normals):
    surface_normals, depth_normals, distortion = geometry
    loss = alpha.new_zeros(())
    if distort:
        values = distortion.reshape(alpha.shape[1:3])
        loss = .01 * (values.mean() if weight is None else (values * weight).sum() / weight.sum().clamp_min(1))
    if normals:
        # Median depth is meaningful only after coverage crosses one half. Require
        # the four adjacent samples used by the depth-to-normal stencil as well.
        valid = alpha[0, ..., 0].detach() > .5
        if weight is not None:
            valid = valid & weight.bool()
        support = valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
        predicted = F.normalize(surface_normals[0, 1:-1, 1:-1], dim=-1, eps=1e-6)
        observed = depth_normals.reshape(surface_normals.shape)[0, 1:-1, 1:-1]
        error = 1 - (predicted * observed).sum(dim=-1).clamp(-1., 1.)
        loss = loss + .05 * (support * error).sum() / support.sum().clamp_min(1)
    return loss


def _gradient(params, view, camera, image, mask, degree, strategy, optimizers, state, step, *,
              sky=None, surface=False, distort=False, normals=False):
    target = torch.as_tensor(np.ascontiguousarray(image), device="cuda", dtype=torch.float32) / 255
    weight = (torch.as_tensor(np.ascontiguousarray(mask), device="cuda", dtype=torch.float32)
              if mask is not None else None)
    height, width = image.shape[:2]
    refine = step < strategy.refine_stop_iter
    distort = distort and min(height, width) >= 3
    normals = normals and min(height, width) >= 3
    rendered, alpha, info, geometry = _render(params, view, camera, width, height, degree, surface=surface,
                                             absgrad=strategy.absgrad and refine, distort=distort, normals=normals)
    if refine:
        strategy.step_pre_backward(params, optimizers, state, step, info)
    loss = _image_loss(rendered[0], target, weight)
    if sky is not None:
        empty = torch.as_tensor(np.ascontiguousarray(sky), device="cuda", dtype=torch.float32)
        loss = loss + _SKY_ALPHA_WEIGHT * (alpha[0, ..., 0] * empty).sum() / empty.sum().clamp_min(1)
    if distort or normals:
        loss = loss + _surface_loss(alpha, geometry, weight, distort=distort, normals=normals)
    loss.backward()
    return loss.detach(), info


def _write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(data)
    for attempt in range(3):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(.03)


def _write_json(path: Path, info: dict) -> None:
    _write_atomic(path, (json.dumps(info, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


@torch.no_grad()
def _preview(params, view, frame, plates, output, step, degree, tile, *, surface=False):
    rgb, mask, _ = plates.get(frame)
    target, mask, _, camera = _resize(rgb, mask, frame.intrinsics, 1280)
    height, width = target.shape[:2]
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    while True:
        try:
            for y in range(0, height, tile):
                for x in range(0, width, tile):
                    bottom, right = min(y + tile, height), min(x + tile, width)
                    image, alpha, info, geometry = _render(params, view, _crop_camera(camera, x, y),
                                                           right - x, bottom - y, degree, surface=surface)
                    rgb[y:bottom, x:right] = (image[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
                    del image, alpha, info, geometry
            break
        except torch.OutOfMemoryError:
            if tile <= 384:
                raise
        tile = max(384, tile * 3 // 4)
        torch.cuda.empty_cache()
    error = (rgb.astype(np.float32) - target.astype(np.float32)) / 255
    mse = float(np.square(error if mask is None else error[mask]).mean())
    psnr = -10 * math.log10(max(mse, 1e-10))
    success, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise RuntimeError(Message("Не удалось сохранить изображение: {0}", output / "preview.png"))
    _write_atomic(output / "preview.png", png.tobytes())
    _write_json(output / "preview.json", {"step": step, "index": frame.plate_index})
    return psnr, [width, height]


@torch.no_grad()
def _export(params, origin, scale, path, *, surface=False):
    means = params["means"].cpu().double().mul_(scale).add_(torch.from_numpy(origin)).float()
    scales = params["scales"].cpu() + math.log(scale)
    if surface:
        # Generic PLY readers display 2DGS discs as thin anisotropic 3D splats.
        scales[:, 2] = scales[:, :2].min(dim=-1).values + math.log(_PLY_SURFACE_THICKNESS)
    quats = F.normalize(params["quats"], dim=-1).cpu()
    gsplat.export_splats(
        means=means, scales=scales, quats=quats, opacities=params["opacities"].cpu(),
        sh0=params["sh0"].cpu(), shN=params["shN"].cpu(),
        format="ply", save_to=str(path),
    )


def _device_info() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError(Message("Для gsplat нужна доступная видеокарта NVIDIA с CUDA."))
    return {"backend": "gsplat", "backend_version": gsplat.__version__,
            "device": torch.cuda.get_device_name(), "cuda_version": torch.version.cuda}


def _probe(surface) -> None:
    device = _device_info()
    means = torch.tensor([[0., 0., 2.]], device="cuda", requires_grad=True)
    quats = torch.tensor([[1., 0., 0., 0.]], device="cuda")
    camera = torch.tensor([[[24., 0., 12.], [0., 24., 12.], [0., 0., 1.]]], device="cuda")
    arguments = (means, quats, torch.full_like(means, .2), torch.tensor([.9], device="cuda"),
                 torch.ones((1, 1, 3), device="cuda"), torch.eye(4, device="cuda")[None], camera, 24, 24)
    if surface:
        rgb = gsplat.rasterization_2dgs(*arguments, sh_degree=0, render_mode="RGB+ED",
                                      depth_mode="median", distloss=True)[0][..., :3]
    else:
        rgb = gsplat.rasterization(*arguments, sh_degree=0, rasterize_mode=_RASTERIZE_MODE)[0]
    rgb.mean().backward()
    if not torch.isfinite(means.grad).all() or rgb.max().item() <= 0:
        raise RuntimeError(Message("Проверка CUDA-рендера gsplat завершилась ошибкой."))
    print(json.dumps(device), flush=True)


def train(request_path: Path) -> None:
    device = _device_info()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    dataset, output = Path(request["dataset"]), Path(request["output"])
    steps, limit = int(request["steps"]), int(request["max_splats"])
    representation = request.get("representation", "3dgs")
    quality = _QUALITY.get(request["preset"])
    if quality is None or steps < 1 or limit < 8 or representation not in {"2dgs", "3dgs"}:
        raise ValueError(Message("Некорректные параметры построения сплат-сцены."))
    surface = representation == "2dgs"
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    frames, points, colors, origin, scale = _load_dataset(dataset, limit)
    output.mkdir(parents=True, exist_ok=True)

    # Use one interior view for evaluating novel-view quality when there is enough coverage.
    holdout = len(frames) >= 8
    preview_id = len(frames) // 2
    training_ids = [i for i in range(len(frames)) if not holdout or i != preview_id]
    view_matrices = np.stack([frame.view for frame in frames])
    views = torch.as_tensor(view_matrices, device="cuda")
    plates = Plates()
    rng = np.random.default_rng(42)
    view_center = None
    if surface:
        view_center = -np.einsum("nji,nj->ni", view_matrices[:, :3, :3], view_matrices[:, :3, 3]).mean(axis=0)
    params, optimizers = _model(points, colors, quality.sh_degree, view_center)
    strategy = CappedStrategy(len(points), limit, steps, quality, surface=surface)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=1.)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=.03 ** (1 / steps))
    room = torch.cuda.mem_get_info()[0] // _MIB
    tile = 1024 if room >= 4096 and limit <= 400_000 else 768
    if room < 2500:
        tile = 512
    warmup = min(800, steps // 10)
    distortion_start = min(3000, max(1, steps * 15 // 100))
    normals_start = min(7000, max(1, steps * 35 // 100))
    order = rng.permutation(training_ids)
    visited = set()
    report_every = max(1, steps // 60)
    preview_every = max(1, (steps + 7) // 8)
    print(f"gsplat {device['backend_version']} · {device['device']} · {representation.upper()} · "
          f"{len(training_ids)} training views", flush=True)

    for step in range(steps):
        slot = step % len(order)
        if slot == 0 and step:
            order = rng.permutation(training_ids)
        i = int(order[slot])
        frame = frames[i]
        rgb, mask, sky = plates.get(frame)
        degree = min(quality.sh_degree, (step + 1) // max(1, min(1000, steps // 5)))
        # Start with whole views, then optimize native-resolution crops to recover fine
        # details. Continue using full views periodically to keep scene-wide coverage.
        coarse = step < warmup or step % 8 == 0
        while True:
            side = min(tile, 768) if coarse else tile
            image, weight, sample_sky, camera = _training_sample(rgb, mask, frame.intrinsics, side, coarse, rng, sky)
            try:
                loss, info = _gradient(params, views[i], camera, image, weight, degree,
                                       strategy, optimizers, state, step, sky=sample_sky, surface=surface,
                                       distort=surface and step >= distortion_start,
                                       normals=surface and step >= normals_start)
                break
            except torch.OutOfMemoryError:
                if tile <= 384:
                    raise
            # Retry this step with a smaller tile before any optimizer state is advanced.
            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            tile = max(384, tile * 3 // 4)
            torch.cuda.empty_cache()
            print(f"gsplat · reduced training tile to {tile}px", flush=True)

        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=not surface)
        del info
        if not len(params["means"]):
            raise RuntimeError(Message("В экспортированном файле PLY нет обученных гауссиан."))
        visited.add(i)
        completed = step + 1
        if completed == 1 or completed % report_every == 0 or completed == steps:
            error = float(loss)
            if not math.isfinite(error):
                raise RuntimeError(Message("Расчёт gsplat потерял численную устойчивость. Проверьте позы и 3D-точки."))
            print(f"gsplat · step {completed}/{steps} · {len(params['means'])} gaussians · loss {error:.5f}", flush=True)
        if request.get("live") and completed % preview_every == 0 and completed < steps:
            _preview(params, views[preview_id], frames[preview_id], plates, output, completed, degree, tile,
                     surface=surface)

    frame = frames[preview_id]
    psnr, resolution = _preview(params, views[preview_id], frame, plates, output, steps, degree, tile, surface=surface)
    _export(params, origin, scale, output / "scene.ply", surface=surface)
    _write_json(output / "result.json", {
        **device, "representation": representation, "rasterize_mode": "classic" if surface else _RASTERIZE_MODE,
        "sh_degree": degree,
        "training_frames": [frames[i].index for i in sorted(visited)],
        "training_views_available": len(training_ids),
        "training_tile_side": tile, "preview_frame": frame.plate_index,
        "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / _MIB),
        "preview": str(output / "preview.png"), "preview_resolution": resolution,
        "preview_is_holdout": holdout, "preview_psnr": round(psnr, 3),
    })


def _train(request_path: Path) -> None:
    try:
        train(request_path)
    except torch.OutOfMemoryError as exc:
        raise RuntimeError(Message(_OUT_OF_MEMORY)) from exc


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m camtrack.gsplat_worker REQUEST.json | --probe | --probe-2dgs")
    if sys.argv[1] in {"--probe", "--probe-2dgs"}:
        run_worker(_probe, sys.argv[1] == "--probe-2dgs")
    else:
        run_worker(_train, Path(sys.argv[1]))
