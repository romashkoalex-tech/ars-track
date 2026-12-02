"""Trim the frame range of a footage branch."""

from dataclasses import replace

from ..graph_shot import _crop_camera, _project_with_range
from ..graph_types import Clip
from ..i18n import Message
from ..image_streams import with_image_range
from ..node_api import IMAGE, NodeSpec, NodeType, number


def _validate(params):
    if params["last"] and params["last"] < params["first"]:
        raise ValueError(Message("Последний кадр должен идти после первого или совпадать с ним."))


def evaluate(_ctx, node, inputs):
    clip = inputs["image"]
    first, last = clip.project.tracking_range
    selected = node.params["first"] - 1, node.params["last"] - 1 if node.params["last"] else last
    if selected[0] < first or selected[1] > last:
        raise ValueError(Message("Диапазон ноды должен быть внутри кадров {0}–{1}.", first + 1, last + 1))
    if clip.image_reader is not None:
        return replace(clip, project=with_image_range(clip.project, selected))
    result = Clip(_project_with_range(clip.project, selected))
    return replace(result, camera=_crop_camera(clip.camera, result)) if clip.camera else result


SPEC = NodeSpec("Диапазон кадров", "film", (IMAGE,), (IMAGE,), (
    number("first", 1, 1, 100_000_000, "Первый кадр"),
    number("last", 0, 0, 100_000_000, "Последний кадр", special_value_text="До конца входного диапазона"),
), "Трекинг", validate_params=_validate)
NODE = NodeType("clip_range", SPEC, evaluate, runnable=False, order=50)
