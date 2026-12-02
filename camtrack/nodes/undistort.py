"""Attach a matching lens rectification recipe to the footage branch."""

from dataclasses import replace

from ..graph_shot import _crop_camera, _require_same_shot
from ..node_api import CAMERA, IMAGE, NodeSpec, NodeType


def evaluate(_ctx, _node, inputs):
    clip, camera = inputs["image"], inputs["camera"]
    _require_same_shot(clip, camera.clip)
    return replace(clip, camera=_crop_camera(camera, clip))


SPEC = NodeSpec("Убрать дисторсию", "stack", (IMAGE, CAMERA), (IMAGE,), group="Сцена и оптика")
NODE = NodeType("undistort", SPEC, evaluate, runnable=False, order=140)
