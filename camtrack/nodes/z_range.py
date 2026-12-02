"""Build a coverage-aware matte for a configurable Z range."""

from ..graph_frames import _matte_stream
from ..i18n import Message
from ..node_render import _range_alpha
from ..node_api import ALPHA, boolean, DEPTH, NodeSpec, NodeType, number, Z_LIMIT


def _validate(params):
    if params["near"] >= params["far"]:
        raise ValueError(Message("Ближняя граница Z должна быть меньше дальней."))


def evaluate(_ctx, node, inputs):
    stream = inputs["z"]

    def read(index, *, max_side=None, cancel=None):
        return _range_alpha(stream.sample(index, max_side=max_side, cancel=cancel, readonly=True), node.params)

    return _matte_stream(stream.clip, read, node, stream)


SPEC = NodeSpec("Диапазон Z", "track", (DEPTH,), (ALPHA,), (
    number("near", 0., 0., Z_LIMIT, "Ближняя граница"), number("far", 1., 0., Z_LIMIT, "Дальняя граница"),
    number("softness", 0., 0., Z_LIMIT, "Плавный переход"), boolean("invert", False, "Инверсия"),
    boolean("auto", True, "Весь диапазон Z"),
), validate_params=_validate)
NODE = NodeType("z_range", SPEC, evaluate, runnable=False, order=180)
