"""Refine a camera solution using the connected Gaussian splat scene."""

from dataclasses import replace

from ..graph_shot import _CACHE_VERSION, _cache, _effective_masks, _file_stamp, _footage_stamp, _solution_key, _stamp
from ..gsplat_render import splat_metadata
from ..i18n import Message
from ..node_api import CAMERA, NodeSpec, NodeType, SPLATS
from ..splat_passes import validate_scene
from ..splat_refine import refine_splats
from ..splats import _mask_file


def _auxiliary_stamps(camera, path, mask_dir):
    sidecars = tuple(_file_stamp(candidate) for candidate in (path.with_suffix(".json"), path.with_name("geometry.json"))
                     if candidate.is_file())
    masks = []
    if mask_dir is not None:
        for frame in camera.solution["frames"]:
            if (mask := _mask_file(mask_dir, frame["file_name"])) is not None:
                masks.append((frame["file_name"], _file_stamp(mask)))
    return sidecars, masks


def evaluate(ctx, node, inputs):
    camera, scene = inputs["camera"], inputs["splats"]
    validate_scene(camera, scene)
    source_signature = camera.solution.get("solve_token") or camera.solution.get("graph_signature")
    source_lineage = camera.solution.get("splat_source_solve_token")
    scene_stamp, footage = _file_stamp(scene.path), _footage_stamp(camera.clip)
    mask_dir = _effective_masks(camera)
    auxiliary = _auxiliary_stamps(camera, scene.path, mask_dir)
    representation = (scene.info or {}).get("representation") or splat_metadata(scene.path).get("representation", "3dgs")
    old_signature = _stamp(_CACHE_VERSION, "refine camera", _solution_key(camera.solution), scene_stamp, footage)
    signature = _stamp(old_signature, 3, representation, auxiliary)
    # A saved 3DGS refinement remains visible until this node is run again.
    aliases = (old_signature,) if not ctx.execute and representation == "3dgs" else ()

    def compute(_cache_dir):
        solution = refine_splats(camera.solution, camera.clip.project.frames_dir, scene.path,
                                 masks_dir=mask_dir, representation=representation, progress=ctx.progress, cancel=ctx.cancel,
                                 live=ctx.progress if ctx.live else None)
        if (scene_stamp != _file_stamp(scene.path) or footage != _footage_stamp(camera.clip)
                or auxiliary != _auxiliary_stamps(camera, scene.path, _effective_masks(camera))):
            raise RuntimeError(Message("Входные данные изменились во время уточнения поз."))
        return ctx.project._model_paths({**solution, "graph_signature": signature}, relative=True)

    value = _cache(ctx, node, signature, SPEC.title, compute, aliases=aliases,
                   valid=lambda row: row.get("graph_signature") in (signature, *aliases))
    solution = ctx.project._model_paths(value, relative=False)
    solution["graph_alignment_settings"] = camera.solution.get("graph_alignment_settings")
    if source_lineage or source_signature:
        solution["splat_source_solve_token"] = source_lineage or source_signature
    return replace(camera, solution=solution)


SPEC = NodeSpec("Уточнить позы по сплатам", "camera", (CAMERA, SPLATS), (CAMERA,), group="Сцена и оптика")
NODE = NodeType("refine_camera", SPEC, evaluate, order=130)
