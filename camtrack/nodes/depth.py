"""Compute or read temporal video depth on the connected plate."""

from dataclasses import asdict

from ..graph_frames import _clip_fingerprint, _fingerprint, _size_at, clip_renderer, validate_source
from ..graph_types import FrameStream
from ..node_render import NodeRenderer
from ..node_api import CAMERA, DEPTH, IMAGE, NodeSpec, NodeType, optional


def evaluate(ctx, node, inputs):
    clip = inputs["image"]
    camera = inputs.get("camera") or clip.camera
    if camera is not None:
        validate_source(clip, camera.clip, require_range=False, require_space=False)
    alignment = camera.alignment if camera is not None else None
    metric_scale = alignment.scale if alignment is not None and alignment.unit is not None else None
    solution = camera.solution if camera is not None else None
    renderer = NodeRenderer(clip.project, solution, objects=(), edits={}, meter_scale=metric_scale)
    geometry = clip_renderer(clip)
    status = renderer.build_depth(ctx.progress, ctx.cancel) if ctx.execute else renderer.depth_status()

    def read(index, *, max_side=None, cancel=None):
        size = _size_at(clip, index, max_side, cancel)
        return renderer._depth(index, size, geometry._lens_at(index))

    signature = None
    if status is not None:
        signature = _fingerprint(_clip_fingerprint(clip), str(renderer._depth_data.fields.filename),
                                 asdict(renderer._depth_data.scale))
    return FrameStream("depth", clip, read, depth_status=status, fingerprint=signature)


SPEC = NodeSpec("Карта глубины", "stack", (IMAGE, optional(CAMERA)), (DEPTH,))
NODE = NodeType("depth", SPEC, evaluate, order=170)
