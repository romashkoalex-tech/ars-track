"""Invert incoming matte alpha."""

from ..graph_frames import _matte_stream
from ..node_render import MatteValue
from ..node_api import ALPHA, NodeSpec, NodeType


def evaluate(ctx, node, inputs):
    stream = inputs["alpha"]

    def read(index, *, max_side=None, cancel=None):
        return MatteValue(1. - stream.sample(index, max_side=max_side, cancel=cancel, readonly=True).pixels)

    return _matte_stream(stream.clip, read, node, stream)


SPEC = NodeSpec("Инверсия матте", "matte", (ALPHA,), (ALPHA,))
NODE = NodeType("invert_matte", SPEC, evaluate, runnable=False, order=220)
