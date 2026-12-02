"""Combine two alpha streams using the operation selected for this node."""

import numpy as np

from ..graph_frames import combine_mattes
from ..node_api import A, ALPHA, B, NodeSpec, NodeType, choice


def _subtract(left, right):
    return left * (1. - right)


OPERATIONS = {"intersect": np.multiply, "union": np.maximum, "subtract": _subtract}


def evaluate(_ctx, node, inputs):
    mode = node.params["operation"]
    # The three original nodes used their operation names as on-disk cache keys.
    return combine_mattes(node, inputs, OPERATIONS[mode], recipe=(mode, {}))


SPEC = NodeSpec("Комбинация масок", "matte", (A, B), (ALPHA,), (
    choice("operation", "intersect", "Операция", (("Пересечение", "intersect"),
           ("Объединение масок", "union"), ("Вычитание масок", "subtract"))),
))
NODE = NodeType("combine_mattes", SPEC, evaluate, runnable=False, order=190)
