"""Reconstruct a cached, colored triangle mesh from calibrated splats."""

from dataclasses import replace
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from ..graph_outputs import _metadata, publish
from ..graph_shot import _cache, _file_stamp, _solution_key, _stamp
from ..graph_types import Mesh
from ..gsplat_render import splat_metadata
from ..i18n import Message
from ..local_tools import ROOT
from ..node_api import CAMERA, MESH, SPLATS, NodeSpec, NodeType, choice, number, optional
from ..project import check_cancel, report, write_json
from ..splat_passes import render_views, validate_scene
from ..splat_refine import find_splat_renderer
from ..splats import _run_process


def _artifacts(textured):
    artifacts = {"mesh": "surface.ply"}
    if textured:
        artifacts.update(obj="surface.obj", material="surface.mtl", texture="surface_color.png")
    return artifacts


def _reconstruct(ctx, node, camera, scene, stage, *, mask_sources=None):
    source = {**splat_metadata(scene.path), **(scene.info or {})}
    if source.get("backend") == "spirula":
        from ..spirula_mesh import reconstruct_spirula

        alignment = camera.alignment
        artifacts = _artifacts(node.params["texture_size"])
        metadata = _metadata(ctx, node, camera.clip)
        metadata.update(artifacts=artifacts, space="scene" if alignment else "tracking",
                        units="meters" if alignment and alignment.unit else "arbitrary",
                        scene_alignment=alignment.metadata() if alignment else None)
        metadata.update(reconstruct_spirula(camera, scene, stage, node.params, artifacts,
                                            source.get("representation", "3dgs"), ctx.progress, ctx.cancel,
                                            mask_sources=mask_sources))
        write_json(stage / "mesh.json", metadata, pretty=True)
        return
    python = find_splat_renderer()
    if python is None:
        raise RuntimeError(Message("Для реконструкции меша нужен Open3D. Запустите Setup.ps1."))
    settings = node.params
    alignment = camera.alignment
    scale = alignment.scale if alignment is not None else 1.
    stage.mkdir()
    with TemporaryDirectory(prefix="mesh-inputs-", dir=stage.parent) as temp:
        work = Path(temp)
        rendered = render_views(camera, scene, work / "views", max_side=settings["max_side"],
                                max_frames=settings["max_frames"], progress=ctx.progress, cancel=ctx.cancel)
        request = work / "fusion.json"
        result = work / "result.json"
        scene_alignment = alignment.metadata() if alignment is not None else None
        write_json(request, {
            "sequence": str((work / "views").resolve()),
            "output": str(stage.resolve()),
            "result": str(result.resolve()),
            "frames": rendered["frames"],
            "normal_source": rendered["normal_source"],
            "voxel_size": settings["voxel_size"] / scale,
            "min_alpha": settings["min_alpha"],
            "texture_size": settings["texture_size"],
            "cleanup": settings["cleanup"],
            "tracking_to_scene": scene_alignment["tracking_to_scene"] if scene_alignment is not None else None,
        })
        report(ctx.progress, Message("Объединение карт глубины · TSDF"))
        _run_process([str(python), "-X", "utf8", "-u", "-m", "camtrack.splat_mesh_worker", str(request.resolve())],
                     ROOT, work / "fusion.log", ctx.cancel, ctx.progress)
        check_cancel(ctx.cancel)
        if not result.is_file():
            raise RuntimeError(Message("Open3D завершил реконструкцию без результата."))
        fusion = json.loads(result.read_text(encoding="utf-8"))
    artifacts = _artifacts(settings["texture_size"])
    if not all((stage / filename).is_file() and (stage / filename).stat().st_size > 0
               for filename in artifacts.values()):
        raise RuntimeError(Message("Open3D завершил реконструкцию без результата."))
    metadata = _metadata(ctx, node, camera.clip)
    metadata.update(
        artifacts=artifacts, space="scene" if alignment else "tracking",
        units="meters" if alignment and alignment.unit else "arbitrary", scene_alignment=scene_alignment,
        renderer=rendered["backend"], devices=rendered["devices"], representation=rendered["representation"],
        depth_source=rendered.get("depth_source"), normal_source=rendered["normal_source"],
        min_alpha=settings["min_alpha"], fusion=fusion,
        voxel_size=fusion["voxel_size_tracking"] * scale,
    )
    write_json(stage / "mesh.json", metadata, pretty=True)


def evaluate(ctx, node, inputs):
    scene = inputs["splats"]
    camera = inputs.get("camera") or scene.camera
    if camera is None:
        raise ValueError(Message("Подключите рассчитанную камеру к ноде меша."))
    validate_scene(camera, scene)
    project = ctx.project.directory
    project_root = project.resolve()
    source = scene.path.resolve()
    if source.is_relative_to(project_root):
        source = source.relative_to(project_root)
    metadata = {**splat_metadata(scene.path), **(scene.info or {})}
    alignment = camera.alignment.metadata() if camera.alignment is not None else None
    signature_version = "mesh spirula 1" if metadata.get("backend") == "spirula" else "mesh 1"
    recipe = dict(node.params)
    cleanup = recipe.pop("cleanup")
    mask_sources = None
    if cleanup != "off":
        recipe["cleanup"] = {"preset": cleanup, "version": 1}
    if signature_version == "mesh spirula 1":
        recipe.pop("min_alpha")
        if metadata.get("representation") != "2dgs":
            recipe.pop("voxel_size")
        if cleanup == "strong":
            from ..spirula_mesh import mesh_mask_sources

            mask_sources = mesh_mask_sources(camera, node.params["max_frames"])
            recipe["cleanup"]["masks"] = [(index, stamp) for index, _, stamp in mask_sources]
    signature = _stamp(signature_version, source.as_posix(), _file_stamp(scene.path), metadata.get("representation"),
                       metadata.get("rasterize_mode"), _solution_key(camera.solution), alignment,
                       camera.clip.project.tracking_range, camera.clip.project.image_size, recipe)
    artifacts = _artifacts(node.params["texture_size"])

    def compute(cache):
        destination = cache / f"mesh-{uuid4().hex[:12]}"

        def reconstruct(stage):
            _reconstruct(ctx, node, camera, scene, stage, mask_sources=mask_sources)
            if mask_sources is not None:
                from ..spirula_mesh import verify_mesh_mask_sources

                verify_mesh_mask_sources(camera, node.params["max_frames"], mask_sources)

        publish(replace(ctx, destination=destination), reconstruct)
        return {"directory": destination.relative_to(project).as_posix()}

    def valid(row):
        directory = project / row["directory"]
        return all((directory / name).is_file() and (directory / name).stat().st_size > 0
                   for name in ("mesh.json", *artifacts.values()))

    record = _cache(ctx, node, signature, SPEC.title, compute, valid=valid)
    directory = project / record["directory"]
    info = json.loads((directory / "mesh.json").read_text(encoding="utf-8"))
    return Mesh(directory / artifacts["mesh"], camera, scene, info)


def export_mesh(ctx, mesh: Mesh):
    def write(stage):
        stage.mkdir()
        for name in ("mesh.json", *_artifacts("obj" in mesh.info["artifacts"]).values()):
            check_cancel(ctx.cancel)
            copyfile(mesh.path.parent / name, stage / name)

    return publish(ctx, write)


SPEC = NodeSpec("Реконструировать меш", "cube", (optional(CAMERA), SPLATS), (MESH,), (
    number("max_frames", 32, 2, 160, "Лимит ракурсов для меша", step=4),
    choice("max_side", 960, "Размер ракурса для меша", tuple((f"{size} px", size)
                                                           for size in (480, 720, 960, 1280, 1600, 1920))),
    number("voxel_size", 0., 0., 1e6, "Воксель в единицах сцены", decimals=6, step=.001, special_value_text="Авто"),
    number("min_alpha", .55, .1, .99, "Порог покрытия · Open3D", step=.05),
    choice("cleanup", "off", "Очистка меша", (("Отключена", "off"), ("Щадящая", "gentle"), ("Усиленная", "strong"))),
    choice("texture_size", 0, "Текстура OBJ", (("Без текстуры", 0), ("1024 px", 1024), ("2048 px", 2048), ("4096 px", 4096))),
), "Сцена и оптика")
NODE = NodeType("reconstruct_mesh", SPEC, evaluate, order=140, auto_preview=True)
