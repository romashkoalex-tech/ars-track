"""Source an existing Gaussian splat PLY file."""

from ..graph_types import Splats
from ..i18n import Message
from ..node_api import NodeSpec, NodeType, SPLATS, string
from ..project import project_asset_path


def evaluate(ctx, node, _inputs):
    path = project_asset_path(ctx.project.directory, node.params["file"]).resolve()
    if path.suffix.lower() != ".ply" or not path.is_file():
        raise ValueError(Message("Выберите существующую сплат-сцену PLY."))
    return Splats(path)


SPEC = NodeSpec("Загрузить сплаты PLY", "splats", outputs=(SPLATS,), parameters=(
    string("file", "", "Файл PLY", file_filter="Гауссовы сплаты (*.ply)"),
), group="Источники")
NODE = NodeType("splat_source", SPEC, evaluate, order=30)
