"""Write the connected depth stream as EXRs with Z and coverage."""

import numpy as np
import OpenEXR

from ..graph_outputs import write_sequence
from ..i18n import Message
from ..node_api import DEPTH, NodeSpec, NodeType


def _write_depth(path, value, metadata):
    if "units" not in metadata:
        metadata.update(units=value.units, display_limits=list(value.limits))
    elif value.units != metadata["units"]:
        raise ValueError(Message("Единицы глубины меняются в пределах диапазона экспорта."))
    coverage = np.asarray(value.coverage, dtype=bool)
    z = np.where(coverage, value.pixels, 0.).astype(np.float32, copy=False)
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    channels = {"Z": z, "coverage": coverage.astype(np.float32)}
    with OpenEXR.File(header, channels) as image:
        image.write(str(path))


def evaluate(ctx, node, inputs):
    channels = {"Z": "FLOAT linear camera-axis depth; 0 = invalid",
                "coverage": "FLOAT valid plate pixels; 0 or 1"}
    return write_sequence(ctx, node, inputs["z"], ".exr", "depth.json", "OpenEXR scanline, ZIP",
                          "Запись Z-depth · {0} / {1}", _write_depth, metadata={"channels": channels})


SPEC = NodeSpec("EXR глубины", "export", (DEPTH,), group="Вывод")
NODE = NodeType("exr_depth", SPEC, evaluate, output=True, order=250,
                family="Запись последовательности", preset="Глубина · EXR Z + coverage")
