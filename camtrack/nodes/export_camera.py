"""Publish the connected camera in the formats selected on this node."""

from ..graph_outputs import publish, write_camera_files
from ..local_tools import find_blender
from ..scene_cubes import export_cubes
from ..node_api import boolean, CAMERA, NodeSpec, NodeType


def evaluate(ctx, node, inputs):
    camera = inputs["camera"]
    formats = {f"make_{key}": node.params[key] for key in ("fbx", "blend", "ae", "c4d")}
    blender = find_blender() if formats["make_fbx"] or formats["make_blend"] else None
    cubes = export_cubes(camera.cubes, camera.alignment)
    return publish(ctx, lambda stage: write_camera_files(
        ctx, camera, stage, blender=blender, cubes=cubes, undistort=node.params["undistort"], **formats))


SPEC = NodeSpec("Экспорт камеры", "export", (CAMERA,), parameters=(
    boolean("fbx", False, "Анимированная камера · FBX"), boolean("blend", False, "Сцена Blender · BLEND"),
    boolean("ae", False, "Композиция After Effects · JSX"), boolean("c4d", False, "Сцена Cinema 4D · C4D / Python"),
    boolean("undistort", False, "Исправленные кадры · PNG"),
), group="Вывод")
NODE = NodeType("export_camera", SPEC, evaluate, output=True, order=260)
