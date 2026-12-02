"""Write the connected alpha stream as a 16-bit PNG sequence."""

import numpy as np

from ..graph_outputs import write_sequence
from ..matte_edit import write_alpha
from ..node_api import ALPHA, NodeSpec, NodeType


def _write_matte(path, value, _metadata):
    write_alpha(path, np.rint(np.clip(value.pixels, 0., 1.) * 65535.).astype(np.uint16))


def evaluate(ctx, node, inputs):
    stream = inputs["alpha"]
    depth = stream.depth_status
    metadata = {"depth": {"units": depth.units, "display_limits": list(depth.limits)}} if depth else {}
    return write_sequence(ctx, node, stream, ".png", "matte.json",
                          "PNG uint16 grayscale; 0 = background; 65535 = foreground",
                          "Запись PNG 16 бит · {0} / {1}", _write_matte, metadata=metadata)


SPEC = NodeSpec("PNG 16 бит", "export", (ALPHA,), group="Вывод")
NODE = NodeType("png", SPEC, evaluate, output=True, order=240,
                family="Запись последовательности", preset="Матте · PNG 16 бит")
