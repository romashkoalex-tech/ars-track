"""Publish STMaps from the connected camera's lens calibration."""

from ..graph_outputs import publish, write_camera_files
from ..i18n import Message
from ..node_api import CAMERA, NodeSpec, NodeType


def evaluate(ctx, _node, inputs):
    def write(stage):
        result = write_camera_files(ctx, inputs["camera"], stage, stmaps=True)
        if "stmaps" not in result:
            raise ValueError(Message("В подключённом решении нет калибровки для экспорта STMap."))

    return publish(ctx, write)


SPEC = NodeSpec("Экспорт STMap", "export", (CAMERA,), group="Вывод")
NODE = NodeType("export_lens", SPEC, evaluate, output=True, order=280)
