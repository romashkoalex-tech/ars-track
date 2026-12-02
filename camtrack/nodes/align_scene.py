"""Apply the local scene alignment to a camera branch."""

from dataclasses import replace

from ..alignment import SceneAlignment
from ..graph_shot import edit_project
from ..project import MANIFEST
from ..node_api import CAMERA, NodeSpec, NodeType


def evaluate(ctx, node, inputs):
    camera = inputs["camera"]
    project = edit_project(ctx, node, camera.clip, camera)
    if not (project.directory / MANIFEST).is_file():
        return camera
    settings = project.data.get("scene_alignment")
    points = {point["id"]: point for point in camera.solution.get("points", ())}
    alignment = SceneAlignment.from_settings(settings, points) if settings else None
    return replace(camera, alignment=alignment, solution={**camera.solution, "graph_alignment_settings": settings})


SPEC = NodeSpec("Привязка сцены", "target", (CAMERA,), (CAMERA,), group="Сцена и оптика")
NODE = NodeType("align_scene", SPEC, evaluate, inline_tool="align_scene", order=90)
