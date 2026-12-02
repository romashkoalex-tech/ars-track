"""Publish calibrated Gaussian render layers as an OpenEXR sequence."""

from tempfile import TemporaryDirectory

import numpy as np
import OpenEXR

from ..graph_outputs import _bounds, _metadata, publish
from ..node_api import CAMERA, SPLATS, NodeSpec, NodeType, boolean, choice, string
from ..project import check_cancel, project_asset_path, write_json
from ..splat_passes import DEPTH_FILTERS, GPU_OPTIONS, RENDER_SIZES, render_size, render_views, view_positions


def _write_exr(path, channels):
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    planes = {key: np.ascontiguousarray(value, dtype=np.float32) for key, value in channels.items()}
    with OpenEXR.File(header, planes) as image:
        image.write(str(path))


def _color_channels(rgb, alpha):
    srgb = rgb.astype(np.float32)
    if rgb.dtype == np.uint8:
        srgb /= 255.
    np.nan_to_num(srgb, copy=False, nan=0., posinf=1., neginf=0.)
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    return dict(zip("RGB", (linear * alpha[..., None]).transpose(2, 0, 1)))


def _channel_spec(names):
    return {"R": "linear sRGB red, premultiplied by A",
            "G": "linear sRGB green, premultiplied by A",
            "B": "linear sRGB blue, premultiplied by A",
            "A": "Gaussian opacity in [0, 1]",
            "Z": "positive camera-axis depth, 0 outside coverage",
            "coverage": "valid depth pixel (0 or 1)",
            **{f"N.{axis}": f"signed world normal {axis}, zero where invalid" for axis in "XYZ"},
            **{f"P.{axis}": f"reconstructed world position {axis}, zero where invalid" for axis in "XYZ"},
            **{f"feature.{name}": "opacity-weighted per-Gaussian attribute, normalized by A" for name in names}}


def _write_sequence(ctx, node, camera, scene, stage):
    stage.mkdir()
    settings = node.params
    feature_file = settings["features"]
    features = project_asset_path(ctx.project.directory, feature_file) if feature_file else None
    alignment = camera.alignment
    scale = alignment.scale if alignment is not None else 1.
    size = render_size(camera.clip.project.image_size, settings["max_side"])
    first, last = _bounds(camera.clip)
    def write_frame(frame, arrays, names):
        z = arrays["depth"]
        alpha = arrays["alpha"]
        valid = z > 0
        transform = np.asarray(frame["world_to_camera"], dtype=np.float32)
        positions = (view_positions(z, frame) - transform[:3, 3]) @ transform[:3, :3]
        normals = arrays["normal"]
        if alignment is not None:
            basis = alignment.basis.astype(np.float32)
            positions = ((positions - alignment.origin.astype(np.float32)) @ basis.T) * scale
            normals = normals @ basis.T
        positions[~valid] = 0.
        channels = {**_color_channels(arrays["rgb"], alpha), "A": alpha, "Z": z * scale, "coverage": valid}
        channels.update((f"N.{axis}", normals[..., i]) for i, axis in enumerate("XYZ"))
        channels.update((f"P.{axis}", positions[..., i]) for i, axis in enumerate("XYZ"))
        channels.update((f"feature.{name}", arrays["features"][..., i]) for i, name in enumerate(names))
        _write_exr(stage / f"{frame['index']:06d}.exr", channels)

    with TemporaryDirectory(prefix="pass-inputs-", dir=stage.parent) as temporary:
        rendered = render_views(camera, scene, temporary, max_side=settings["max_side"], devices=settings["devices"],
                                features=features, progress=ctx.progress, cancel=ctx.cancel,
                                on_frame=write_frame, float_rgb=True, depth_filter=settings["depth_filter"],
                                use_shot_mask=settings["use_shot_mask"])
    rendered_indices = {frame["index"] for frame in rendered["frames"]}
    gaps = [index for index in range(first, last + 1) if index not in rendered_indices]
    channel_spec = _channel_spec(rendered["feature_names"])
    if gaps:
        zero = np.zeros(size[::-1], np.float32)
        empty = dict.fromkeys(channel_spec, zero)
        for index in gaps:
            check_cancel(ctx.cancel)
            _write_exr(stage / f"{index:06d}.exr", empty)
    metadata = _metadata(ctx, node, camera.clip)
    metadata.update(
        sequence="{plate_index:06d}.exr", format="OpenEXR scanline, ZIP, FLOAT", space="undistorted",
        rgb_space="linear_srgb", resolution=list(size), channels=channel_spec, missing_camera_frames=gaps,
        units="meters" if alignment is not None and alignment.unit else "tracking_units",
        geometry_space="scene" if alignment is not None else "tracking",
        scene_alignment=alignment.metadata() if alignment is not None else None, **rendered,
    )
    write_json(stage / "splat_passes.json", metadata, pretty=True)


def evaluate(ctx, node, inputs):
    return publish(ctx, lambda stage: _write_sequence(ctx, node, inputs["camera"], inputs["splats"], stage))


SPEC = NodeSpec("Экспорт VFX-проходов из сплатов", "export", (CAMERA, SPLATS), parameters=(
    choice("max_side", 0, "Размер VFX-проходов", RENDER_SIZES),
    choice("devices", "auto", "Видеокарты для рендера", GPU_OPTIONS),
    choice("depth_filter", "surface", "Фильтрация глубины", DEPTH_FILTERS),
    boolean("use_shot_mask", True, "Маска трекинга для Z", visible_when=("depth_filter", "surface")),
    string("features", "", "Файл признаков (необязательно)", file_filter="Файл признаков (*.npz)"),
), group="Вывод")
NODE = NodeType("export_splat_passes", SPEC, evaluate, output=True, order=300)
