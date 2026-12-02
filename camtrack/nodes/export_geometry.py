"""Publish the connected point cloud, primitives and Gaussian splat scene."""

from ..exporter import _run_process
from ..graph_outputs import _bounds, _metadata, publish
from ..gsplat_render import splat_metadata
from ..i18n import Message
from ..project import check_cancel, report, write_json
from ..scene_cubes import CUBE_FACES, CUBE_VERTICES, export_cubes
from ..scene_geometry import export_cloud, write_cube_obj
from ..node_api import CAMERA, NodeSpec, NodeType, optional, SPLATS


def _same_solve(camera, splats):
    if splats is None or splats.clip is None:
        return False
    if splats.clip.project.frames_dir.resolve() != camera.clip.project.frames_dir.resolve():
        return False
    token = camera.solution.get("solve_token") or camera.solution.get("graph_signature")
    source = (splats.info or {}).get("source_solve_token")
    return bool(source and source in (token, camera.solution.get("splat_source_solve_token")))


def _copy_splats(ctx, source, destination):
    report(ctx.progress, Message("Запись сцены Gaussian Splats · PLY"))
    with source.open("rb") as stream, destination.open("wb") as output:
        while chunk := stream.read(4 * 1024 * 1024):
            check_cancel(ctx.cancel)
            output.write(chunk)


def _geometry_output(ctx, node, inputs, stage):
    camera, splats = inputs.get("camera"), inputs.get("splats")
    clip = camera.clip if camera is not None else None
    if clip is None and splats is not None:
        clip = splats.clip
    metadata = _metadata(ctx, node, clip)
    artifacts = {}
    stage.mkdir()
    if splats is not None:
        artifact = artifacts["splats"] = "gaussian_scene.ply"
        _copy_splats(ctx, splats.path, stage / artifact)
        info = {**splat_metadata(splats.path), **(splats.info or {})}
        metadata["splats"] = {"space": "tracking" if splats.clip is not None else "ply_native",
                             **{key: info[key] for key in ("backend", "rasterize_mode", "representation") if key in info}}
        if splats.clip is not None:
            metadata["splats"]["plate_range"] = list(_bounds(splats.clip))
    if camera is not None:
        alignment = camera.alignment
        metadata["space"] = "scene" if alignment else "tracking"
        metadata["units"] = "meters" if alignment and alignment.unit else "arbitrary"
        if alignment:
            metadata["scene_alignment"] = alignment.metadata()
        if camera.cubes:
            artifact = artifacts["primitives"] = "scene_objects.obj"
            geometry = {"objects": export_cubes(camera.cubes, alignment),
                        "vertices": CUBE_VERTICES, "faces": CUBE_FACES}
            check_cancel(ctx.cancel)
            write_cube_obj(stage / artifact, geometry, metric=bool(alignment and alignment.unit))
        centers = splats.path if _same_solve(camera, splats) else None
        if centers or camera.solution.get("points"):
            artifact = artifacts["cloud"] = "scene_points.ply"
            report(ctx.progress, Message("Экспорт цветного облака"))
            metadata["cloud"] = export_cloud(
                camera.solution, stage / artifact, stage.parent, splats=centers, alignment=alignment,
                run_process=_run_process, cancel=ctx.cancel,
            )
    if not artifacts:
        raise ValueError(Message("В подключённой ветке нет геометрии для экспорта."))
    write_json(stage / "geometry.json", {**metadata, "artifacts": artifacts}, pretty=True)


def evaluate(ctx, node, inputs):
    return publish(ctx, lambda stage: _geometry_output(ctx, node, inputs, stage))


SPEC = NodeSpec("Экспорт геометрии", "export", (optional(CAMERA), optional(SPLATS)), group="Вывод")
NODE = NodeType("export_geometry", SPEC, evaluate, output=True, order=290)
