"""Source footage for the open project."""

from ..graph_shot import _legacy_camera, _project_with_range
from ..graph_types import Clip
from ..i18n import Message
from ..node_api import boolean, choice, IMAGE, NodeSpec, NodeType


_FPS = (("Из файла", "auto"), ("23,976", "24000/1001"), ("24", "24/1"), ("25", "25/1"),
        ("29,97", "30000/1001"), ("30", "30/1"), ("50", "50/1"), ("59,94", "60000/1001"), ("60", "60/1"))


def evaluate(ctx, node, _inputs):
    project = ctx.project
    if not project.frames:
        raise ValueError(Message("Сначала импортируйте видео."))
    if node.params["legacy_optics"]:
        return Clip(project, _legacy_camera(project, required=False))
    return Clip(_project_with_range(project, (0, len(project.frames) - 1)))


SPEC = NodeSpec("Футаж", "film", outputs=(IMAGE,), parameters=(
    choice("fps", "auto", "FPS импорта", _FPS), boolean("legacy_optics", False),
), group="Источники")
NODE = NodeType("footage", SPEC, evaluate, runnable=False, order=10)
