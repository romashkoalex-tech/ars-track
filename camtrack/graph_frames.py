"""Frame sampling, source-space validation and stream composition shared by image nodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
import json

from .graph_types import Clip, FrameStream
from .i18n import Message
from .matte_edit import _preview_size
from .node_render import MatteValue, NodeRenderer, PlateValue, _ObjectAlpha
from .project import check_cancel


def clip_renderer(clip):
    """The only lens recipe for a clip is the one on its image branch."""
    if clip.image_reader is not None:
        raise ValueError(Message("Для этой ноды подключите футаж с декодированными кадрами."))
    solution = clip.camera.solution if clip.camera is not None else None
    return NodeRenderer(clip.project, solution, objects=(), edits={})


def _source_identity(clip):
    project = clip.project
    return (str(project.frames_dir.resolve()), str(Fraction(project.fps)), project.image_size,
            [frame["file_name"] for frame in project.frames])


def _optics_identity(clip):
    if clip.camera is None:
        return None
    renderer = clip_renderer(clip)
    cameras = {key: (raw["model"], raw["width"], raw["height"], tuple(raw["params"]))
               for key, raw in renderer._cameras.items()}
    first, last = renderer.bounds
    return tuple(cameras.get(renderer._camera(index)) for index in range(first, last + 1))


def validate_source(left, right, *, require_range=True, require_space=True):
    """Require wire samples to name the same source frames and coordinate system."""
    if left.project is not right.project and _source_identity(left) != _source_identity(right):
        raise ValueError(Message("Входы ноды должны использовать один и тот же футаж."))
    if require_range and left.project.tracking_range != right.project.tracking_range:
        raise ValueError(Message("Входы ноды должны использовать один и тот же диапазон кадров."))
    if require_space and left.camera is not right.camera and _optics_identity(left) != _optics_identity(right):
        raise ValueError(Message("Входы ноды используют разные координаты изображения. Согласуйте коррекцию оптики."))


def _fingerprint(*parts):
    return sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _clip_fingerprint(clip):
    return _fingerprint(_source_identity(clip), clip.project.tracking_range, _optics_identity(clip))


def _size_at(clip, index, max_side, cancel):
    check_cancel(cancel)
    first, last = clip.project.tracking_range
    if not first <= index <= last:
        raise ValueError(Message("Кадр {0} находится за границами отрезка · {1}–{2}.", index + 1, first + 1, last + 1))
    return _preview_size(clip.project.image_size[::-1], max_side)


def plate_stream(clip) -> FrameStream:
    renderer = clip_renderer(clip) if clip.image_reader is None else None

    def read(index, *, max_side=None, cancel=None):
        size = _size_at(clip, index, max_side, cancel)
        if clip.image_reader is not None:
            return PlateValue(clip.image_reader(index, size, cancel))
        return renderer._plate(index, size, renderer._lens_at(index))

    return FrameStream("image", clip, read)


@dataclass(frozen=True)
class _MatteRead:
    clip: Clip
    renderer: NodeRenderer
    recipe: _ObjectAlpha
    raw_fingerprint: str
    edit_fingerprint: str

    def __call__(self, index, *, max_side=None, cancel=None):
        size = _size_at(self.clip, index, max_side, cancel)
        return self.renderer._matte(self.recipe, index, size, self.renderer._lens_at(index))

    def fingerprint(self):
        return _fingerprint(self.raw_fingerprint, self.edit_fingerprint if self.recipe.use_project_edits else None,
                            [asdict(settings) for settings in self.recipe.settings])


def _object_stream(read):
    refined = replace(read, recipe=replace(read.recipe, use_project_edits=True))
    return FrameStream("matte", read.clip, read, read_refined=refined, fingerprint=read.fingerprint())


def _matte_stream(clip, read, node, *sources, recipe=None):
    signatures = [source.fingerprint for source in sources]
    kind, params = recipe if recipe is not None else (node.kind, dict(node.params))
    signature = _fingerprint(kind, params, signatures) if all(signatures) else None
    depth = {source.depth_status for source in sources if source.depth_status is not None}
    status = next(iter(depth)) if len(depth) == 1 else None
    return FrameStream("matte", clip, read, depth_status=status, fingerprint=signature, sources=sources)


def combine_mattes(node, inputs, operation, *, recipe=None):
    left, right = inputs["a"], inputs["b"]
    validate_source(left.clip, right.clip)

    def read(index, *, max_side=None, cancel=None):
        a = left.sample(index, max_side=max_side, cancel=cancel, readonly=True).pixels
        b = right.sample(index, max_side=max_side, cancel=cancel, readonly=True).pixels
        if a.shape != b.shape:
            raise ValueError(Message("Входы ноды должны иметь одинаковое разрешение."))
        return MatteValue(operation(a, b))

    return _matte_stream(left.clip, read, node, left, right, recipe=recipe)


def evaluate_frame(ctx, node, inputs) -> FrameStream:
    from .node_catalog import CATALOG

    return CATALOG[node.kind].evaluate(ctx, node, inputs)
