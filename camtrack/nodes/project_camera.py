"""Source camera data from a previously solved project."""

from ..graph_shot import PROFILES, _crop_camera, _legacy_camera
from ..node_api import CAMERA, choice, IMAGE, NodeSpec, NodeType


def evaluate(ctx, node, inputs):
    return _crop_camera(_legacy_camera(ctx.project, node.params["profile"]), inputs["image"])


SPEC = NodeSpec("Камера из проекта", "camera", (IMAGE,), (CAMERA,), (
    choice("profile", "auto", "Результат проекта", (("Авто", "auto"), *PROFILES)),
), "Источники")
NODE = NodeType("project_camera", SPEC, evaluate, order=20)
