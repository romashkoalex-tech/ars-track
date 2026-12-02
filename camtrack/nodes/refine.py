"""Refine the incoming object's contour and alpha without modifying its take."""

from dataclasses import replace

from ..graph_frames import _MatteRead, _matte_stream, _object_stream
from ..matte_edit import AlphaSettings, _tune_alpha
from ..node_render import MatteValue
from ..node_api import ALPHA, boolean, NodeSpec, NodeType, number, REFINE_LIMIT


def evaluate(ctx, node, inputs):
    stream = inputs["alpha"]
    settings = AlphaSettings(shift=node.params["shift"], feather=node.params["feather"])
    if isinstance(stream.read, _MatteRead):
        source = stream.read
        recipe = replace(source.recipe,
                         use_project_edits=source.recipe.use_project_edits or node.params["use_project_edits"],
                         settings=(*source.recipe.settings, settings) if settings != AlphaSettings() else source.recipe.settings)
        return _object_stream(replace(source, recipe=recipe))

    def read(index, *, max_side=None, cancel=None):
        alpha = stream.sample(index, max_side=max_side, cancel=cancel, readonly=True).pixels
        width, height = stream.clip.project.image_size
        scale = min(alpha.shape[1] / width, alpha.shape[0] / height)
        return MatteValue(_tune_alpha(alpha, settings, scale))

    return _matte_stream(stream.clip, read, node, stream)


SPEC = NodeSpec("Доводка", "target", (ALPHA,), (ALPHA,), (
    boolean("use_project_edits", True, "Применять правки матте"),
    number("shift", 0., -REFINE_LIMIT, REFINE_LIMIT, "Смещение контура", " px"),
    number("feather", 0., 0., REFINE_LIMIT, "Смягчение", " px"),
))
NODE = NodeType("refine", SPEC, evaluate, runnable=False, order=160)
