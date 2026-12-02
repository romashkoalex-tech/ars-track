"""Lazy RGB clips with complete timeline and output-resolution metadata."""

from copy import copy

import cv2

from .graph_frames import _clip_fingerprint
from .graph_shot import _footage_stamp, _stamp
from .graph_types import Clip
from .i18n import Message
from .project import ShotProject


MAX_DIMENSION = 16384
_MAX_PIXELS = 64 * 1024 ** 2


class ImageProject(ShotProject):
    def __init__(self, directory, data, frames_dir):
        super().__init__(directory, data)
        self._frames_dir = frames_dir

    @property
    def frames_dir(self):
        return self._frames_dir

    def _checked_range(self, bounds):
        if isinstance(bounds, (tuple, list)) and len(bounds) == 2 and all(type(i) is int for i in bounds):
            if 0 <= bounds[0] == bounds[1] < len(self.frames):
                return tuple(bounds)
        return super()._checked_range(bounds)


def with_image_range(project, bounds):
    result = copy(project)
    result.data = {**project.data, "tracking_range": list(project._checked_range(bounds))}
    return result


def clip_revision(clip):
    if clip.image_revision is not None:
        return _stamp(clip.image_revision(), clip.project.tracking_range)
    return _stamp(_clip_fingerprint(clip), _footage_stamp(clip))


def validate_size(size):
    width, height = size
    if not (0 < min(size) <= max(size) <= MAX_DIMENSION and width * height <= _MAX_PIXELS):
        raise ValueError(Message("Выходное разрешение {0} × {1} недопустимо.", width, height))
    return width, height


def input_size(project, fallback=(1280, 720)):
    return project.image_size if project.frames else fallback


def image_clip(ctx, node, timeline, size, read, revision, *, source_key=None):
    size = validate_size(size)
    if timeline.frames:
        frames = timeline.frames
        bounds = timeline.tracking_range
    else:
        frames = [{"index": 0, "file_name": "000000.png", "time_seconds": 0.,
                   "source_frame": 0, "source_time_seconds": 0.}]
        bounds = (0, 0)
    key = _stamp(node.kind, dict(node.params), size, timeline.fps, source_key)
    frames_dir = ctx.node_dir(node.id) / "images" / key
    data = {"version": 1, "title": timeline.data.get("title", ""), "fps": timeline.fps, "frames": frames,
            "tracking_range": list(bounds), "image_size": list(size)}
    project = ImageProject(ctx.project.directory, data, frames_dir)
    return Clip(project, image_reader=read, image_revision=lambda: _stamp(key, revision()))


def resize_pixels(pixels, size, interpolation=None):
    source = pixels.shape[1::-1]
    if source == size:
        return pixels
    if interpolation is None:
        interpolation = cv2.INTER_AREA if size[0] < source[0] or size[1] < source[1] else cv2.INTER_LINEAR
    return cv2.resize(pixels, size, interpolation=interpolation)
