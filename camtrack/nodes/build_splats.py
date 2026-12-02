"""Train Gaussian splats from the connected camera's footage and effective masks."""

from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .. import splats
from ..graph_frames import _size_at
from ..graph_shot import _CACHE_VERSION, _cache, _effective_masks, _file_stamp, _footage_stamp, _path_fields, _solution_key, _stamp
from ..graph_types import Clip, FrameStream, Splats
from ..i18n import Message
from ..node_api import CAMERA, SPLATS, NodeSpec, NodeType, Port, boolean, choice, number
from ..node_render import MatteValue
from ..project import read_gray


def _mask_stamps(solution, directory):
    if directory is None:
        return []
    return [
        (frame["file_name"], _file_stamp(path)) for frame in solution["frames"]
        if (path := splats._mask_file(directory, frame["file_name"])) is not None
    ]


def _sky_stream(project, info, signature, enabled):
    clip = Clip(project)
    directory = Path(info["sky_masks"]) if enabled else None
    indices = frozenset(info["sky_mask_frames"]) if enabled else frozenset()
    missing = Message("Маска неба доступна на кадрах, отобранных для обучения." if enabled
                      else "Исключение неба отключено в параметрах ноды.")

    def read(index, *, max_side=None, cancel=None):
        size = _size_at(clip, index, max_side, cancel)
        if index not in indices:
            return MatteValue(np.zeros(size[::-1], dtype=np.float32), missing)
        mask = read_gray(directory / f"{index:06d}.png")
        if mask.shape[::-1] != size:
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        return MatteValue(mask.astype(np.float32) / 255.)

    return FrameStream("matte", clip, read, fingerprint=_stamp(signature, "sky"))


def evaluate(ctx, node, inputs):
    camera = inputs["camera"]
    params = node.params
    engine = params["engine"]
    representation = params["representation"]
    exclude_sky = params["exclude_sky"]
    previous_settings = {"steps": params["steps"], "max_splats": params["limit"], "max_side": params["max_side"]}
    settings = splats.reconstruction_settings(params["preset"], max_frames=params["max_frames"], **previous_settings)
    if representation == "2dgs":
        if engine == "brush":
            raise ValueError(Message(splats.SURFACE_ENGINE_ERROR))
        settings["representation"] = representation
    mask_dir = _effective_masks(camera)
    mask_stamps = _mask_stamps(camera.solution, mask_dir)
    solve, footage = _solution_key(camera.solution, measured=True), _footage_stamp(camera.clip)
    gsplat_key = _stamp(_CACHE_VERSION, "gsplat", splats.GSPLAT_CACHE_VERSION, solve, footage, settings, mask_stamps)
    brush_key = _stamp(_CACHE_VERSION, "brush", splats.BRUSH_CACHE_VERSION, solve, footage, settings, mask_stamps)
    spirula_key = _stamp(_CACHE_VERSION, "spirula", splats.SPIRULA_CACHE_VERSION, solve, footage, settings, mask_stamps)
    keys = {"gsplat": gsplat_key, "spirula": spirula_key, "brush": brush_key}
    legacy_auto = _stamp(_CACHE_VERSION, "auto splats", gsplat_key, brush_key)
    auto_key = _stamp(_CACHE_VERSION, "auto splats", gsplat_key, spirula_key, brush_key)
    if engine == "auto":
        signature = auto_key
        aliases = (legacy_auto, gsplat_key) if representation == "3dgs" else (gsplat_key,)
        if not ctx.execute:
            aliases += (spirula_key,)
            if representation == "3dgs":
                aliases += (brush_key,)
                if settings["preset"] == "custom" and settings["max_frames"] == 100:
                    aliases += (_stamp(_CACHE_VERSION, "splats", solve, footage, previous_settings),)
    else:
        signature, aliases = keys[engine], (auto_key,)

    sky_model = None
    sky_settings = {}
    if exclude_sky:
        from ..sky_segmentation import SKY_MODEL_ID
        from ..splat_sky import SKY_MASK_REVISION

        sky_model = SKY_MODEL_ID
        signature = _stamp(signature, "exclude_sky", sky_model, SKY_MASK_REVISION)
        aliases = tuple(_stamp(alias, "exclude_sky", sky_model, SKY_MASK_REVISION) for alias in aliases)
        sky_settings = {"exclude_sky": True, "sky_cache": ctx.node_dir(node.id) / "cache" / "sky-masks"}

    def compute(cache):
        directory = cache / f"scene-{uuid4().hex[:12]}"
        result = splats.build_splats(camera.solution, camera.clip.project.frames_dir, directory, engine=engine,
                                     masks_dir=mask_dir, progress=ctx.progress, cancel=ctx.cancel,
                                     live=ctx.progress if ctx.live else None, **settings, **sky_settings)
        if footage != _footage_stamp(camera.clip) or mask_stamps != _mask_stamps(camera.solution, _effective_masks(camera)):
            raise RuntimeError(Message("Кадры или маски изменились во время обучения сплатов."))
        return _path_fields(ctx.project, result, relative=True)

    def valid(row):
        info = _path_fields(ctx.project, row, relative=False)
        if (row.get("representation", "3dgs") != representation
                or engine != "auto" and row.get("backend") != engine or not Path(info["ply"]).is_file()):
            return False
        if sky_model is None:
            return True
        if row.get("sky_mask_enabled") is not True or row.get("sky_mask_model") != sky_model:
            return False
        directory, indices = Path(info["sky_masks"]), row["sky_mask_frames"]
        return bool(indices) and all((directory / f"{index:06d}.png").is_file() for index in indices)

    result = _cache(ctx, node, signature, SPEC.title, compute, aliases=aliases, valid=valid)
    info = _path_fields(ctx.project, result, relative=False)
    scene = Splats(Path(info["ply"]), camera.clip, info, camera=camera)
    return {"splats": scene, "sky": _sky_stream(camera.clip.project, info, signature, exclude_sky)}


SKY = Port("sky", "Маска неба", "matte", explicit_preview=True)
SPEC = NodeSpec("Построить сплат-сцену", "splats", (CAMERA,), (SPLATS, SKY), (
    choice("engine", "auto", "Движок сплатов", splats.SPLAT_ENGINES),
    choice("representation", "3dgs", "Представление сплатов", splats.SPLAT_REPRESENTATIONS),
    choice("preset", "custom", "Режим реконструкции", splats.RECONSTRUCTION_MODES),
    boolean("exclude_sky", False, "Исключать небо"),
    number("steps", 1500, 20, 30000, "Шаги обучения", step=100, visible_when=("preset", "custom")),
    number("limit", 150000, 1000, 1000000, "Лимит гауссиан", step=10000, visible_when=("preset", "custom")),
    choice("max_side", 960, "Размер обучения", splats.TRAINING_SIZES, visible_when=("preset", "custom")),
    number("max_frames", 100, 4, 1000, "Лимит кадров обучения", step=10, visible_when=("preset", "custom")),
), "Сцена и оптика")
NODE = NodeType("build_splats", SPEC, evaluate, order=120)
