"""Attach the test primitives authored on a camera branch."""

from dataclasses import replace

from ..graph_shot import edit_project
from ..scene_cubes import load_cubes
from ..node_api import CAMERA, NodeSpec, NodeType


def evaluate(ctx, node, inputs):
    camera = inputs["camera"]
    project = edit_project(ctx, node, camera.clip, camera)
    points = {point["id"]: point for point in camera.solution.get("points", ())}
    return replace(camera, cubes=tuple(load_cubes(project.data, points)))


SPEC = NodeSpec("Примитивы", "cube", (CAMERA,), (CAMERA,), group="Сцена и оптика")
NODE = NodeType("primitives", SPEC, evaluate, inline_tool="primitives", order=100)
