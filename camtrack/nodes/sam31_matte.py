"""Generate an independent SAM 3.1 video matte."""

from ..node_api import ALPHA, boolean, IMAGE, NodeSpec, NodeType, number, Parameter, string
from .matte import _matte_id, evaluate


SPEC = NodeSpec("Матте SAM 3.1", "matte", (IMAGE,), (ALPHA,), (
    Parameter("object_id", "", _matte_id),
    string("text_prompt", "", "Текстовая подсказка", max_length=512),
    boolean("refine", False, "Уточнять край по RGB"),
    number("edge_width", 4, 0, 160, "Полоса уточнения", " px"),
))
NODE = NodeType("sam31_matte", SPEC, evaluate, inline_tool="matte", order=155)
