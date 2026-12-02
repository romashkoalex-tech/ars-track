"""Make rendered depth and coverage available to compositing nodes."""

from dataclasses import replace
from uuid import uuid4

import cv2
import numpy as np

from ..graph_frames import _size_at
from ..graph_shot import _cache, _file_stamp, _solution_key, _stamp
from ..graph_types import FrameStream
from ..gsplat_render import splat_metadata
from ..i18n import Message
from ..node_api import ALPHA, CAMERA, DEPTH, SPLATS, NodeSpec, NodeType, boolean, choice
from ..node_render import DepthStatus, DepthValue, MatteValue
from ..project import check_cancel
from ..splat_passes import DEPTH_FILTERS, GPU_OPTIONS, depth_mask_paths, render_views, validate_scene
from ..splats import _training_workspace


def _limits(directory, indices):
    samples = []
    step = max(1, len(indices) // 12)
    for index in indices[::step]:
        with np.load(directory / f"{index}.npz", allow_pickle=False) as stored:
            z = stored["depth"][::12, ::12]
            samples.append(z[z > 0])
    values = np.concatenate(samples)
    if not len(values):
        return [1.e-3, 1.]
    low, high = np.percentile(values, (2, 98))
    return [float(low), float(max(high, low * 1.02))]


def _mask_stamps(camera):
    return tuple((index, _file_stamp(path)) for index, path in sorted(depth_mask_paths(camera).items()))


def evaluate(ctx, node, inputs):
    camera, scene = inputs["camera"], inputs["splats"]
    validate_scene(camera, scene)
    clip = replace(camera.clip, camera=camera)
    alignment = camera.alignment
    scale = alignment.scale if alignment is not None else 1.
    units = "meters" if alignment is not None and alignment.unit else "tracking_units"
    asset = _file_stamp(scene.path)
    metadata = {**splat_metadata(scene.path), **(scene.info or {})}
    source = scene.path.resolve()
    project_dir = ctx.project.directory.resolve()
    if source.is_relative_to(project_dir):
        source = source.relative_to(project_dir)
    raw_signature = _stamp("splat depth 1", source.as_posix(), asset, metadata.get("rasterize_mode"),
                           metadata.get("representation"), _solution_key(camera.solution), clip.project.tracking_range,
                           clip.project.image_size, node.params["devices"])
    depth_filter = node.params["depth_filter"]
    use_shot_mask = depth_filter == "surface" and node.params["use_shot_mask"]
    masks = _mask_stamps(camera) if use_shot_mask else ()
    signature = _stamp("splat depth 2", raw_signature, depth_filter, masks)
    aliases = (raw_signature,) if depth_filter == "raw" and not ctx.execute else ()

    def compute(cache):
        destination = cache / f"depth-{uuid4().hex[:12]}"
        with _training_workspace(cache) as work:
            depth = work / "frames"
            result = render_views(camera, scene, depth, devices=node.params["devices"],
                                  progress=ctx.progress, cancel=ctx.cancel, depth_only=True,
                                  depth_filter=depth_filter, use_shot_mask=use_shot_mask)
            indices = [frame["index"] for frame in result["frames"]]
            limits = _limits(depth, indices)
            check_cancel(ctx.cancel)
            if use_shot_mask and _mask_stamps(camera) != masks:
                raise ValueError(Message("Маски трекинга изменились во время рендера глубины."))
            depth.rename(destination)
        return {"directory": destination.relative_to(ctx.project.directory).as_posix(),
                "limits": limits, "indices": indices}

    def is_valid(row):
        directory = ctx.project.directory / row["directory"]
        return all((directory / f"{index}.npz").is_file() for index in row["indices"])

    record = _cache(ctx, node, signature, SPEC.title, compute, valid=is_valid, aliases=aliases)
    directory = ctx.project.directory / record["directory"]
    indices = set(record["indices"])
    limits = tuple(x * scale for x in record["limits"])
    status = DepthStatus(units, limits, *clip.project.tracking_range)

    def sample(index, plane, max_side, cancel):
        size = _size_at(clip, index, max_side, cancel)
        if index not in indices:
            return np.zeros(size[::-1], dtype=np.float32)
        with np.load(directory / f"{index}.npz", allow_pickle=False) as stored:
            pixels = stored[plane]
        if pixels.shape != size[::-1]:
            interpolation = cv2.INTER_NEAREST if plane == "depth" else cv2.INTER_AREA
            pixels = cv2.resize(pixels, size, interpolation=interpolation)
        return pixels

    def read_depth(index, *, max_side=None, cancel=None):
        z = sample(index, "depth", max_side, cancel) * scale
        return DepthValue(z, z > 0, units, limits)

    def read_alpha(index, *, max_side=None, cancel=None):
        return MatteValue(sample(index, "alpha", max_side, cancel))

    return {"z": FrameStream("depth", clip, read_depth, depth_status=status,
                             fingerprint=_stamp(signature, "z", scale, units)),
            "alpha": FrameStream("matte", clip, read_alpha, fingerprint=_stamp(raw_signature, "alpha"))}


SPEC = NodeSpec("Глубина и покрытие из сплатов", "stack", (CAMERA, SPLATS), (DEPTH, ALPHA), (
    choice("devices", "auto", "Видеокарты для рендера", GPU_OPTIONS),
    choice("depth_filter", "surface", "Фильтрация глубины", DEPTH_FILTERS),
    boolean("use_shot_mask", True, "Маска трекинга для Z", visible_when=("depth_filter", "surface")),
))
NODE = NodeType("splat_depth", SPEC, evaluate, order=175)
