"""Crop an image branch in source pixel coordinates."""

import numpy as np

from ..graph_frames import plate_stream
from ..i18n import Message
from ..image_streams import MAX_DIMENSION, clip_revision, image_clip, resize_pixels
from ..node_api import IMAGE, NodeSpec, NodeType, number


def evaluate(ctx, node, inputs):
    clip = inputs["image"]
    source_width, source_height = clip.project.image_size
    x, y = (node.params[key] for key in ("x", "y"))
    width = node.params["width"] or source_width - x
    height = node.params["height"] or source_height - y
    if min(width, height) < 1 or x + width > source_width or y + height > source_height:
        raise ValueError(Message("Область обрезки должна находиться внутри кадра {0} × {1}.", source_width, source_height))
    if (width, height) == (source_width, source_height):
        return clip
    source = plate_stream(clip)

    def read(index, size, cancel):
        pixels = source.sample(index, cancel=cancel, readonly=True).pixels
        return np.ascontiguousarray(resize_pixels(pixels[y:y + height, x:x + width], size))

    return image_clip(ctx, node, clip.project, (width, height), read, lambda: clip_revision(clip),
                      source_key=str(clip.project.frames_dir))


SPEC = NodeSpec("Кадрирование (Crop)", "fit", (IMAGE,), (IMAGE,), (
    number("x", 0, 0, MAX_DIMENSION, "Слева", " px"),
    number("y", 0, 0, MAX_DIMENSION, "Сверху", " px"),
    number("width", 0, 0, MAX_DIMENSION, "Ширина", " px", special_value_text="До края кадра"),
    number("height", 0, 0, MAX_DIMENSION, "Высота", " px", special_value_text="До края кадра"),
), group="Изображение")
NODE = NodeType("crop", SPEC, evaluate, runnable=False, order=20)
