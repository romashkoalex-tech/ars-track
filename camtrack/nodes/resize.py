"""Resize still images and video frames while retaining the source timeline."""

import cv2

from ..graph_frames import plate_stream
from ..image_streams import MAX_DIMENSION, clip_revision, image_clip, resize_pixels, validate_size
from ..node_api import IMAGE, NodeSpec, NodeType, choice, number


_FILTERS = {"auto": None, "nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR,
            "area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


def evaluate(ctx, node, inputs):
    clip = inputs["image"]
    source_width, source_height = clip.project.image_size
    width, height = (node.params[key] for key in ("width", "height"))
    if not (width or height):
        return clip
    width = width or max(1, round(source_width * height / source_height))
    height = height or max(1, round(source_height * width / source_width))
    output = validate_size((width, height))
    if output == (source_width, source_height):
        return clip
    source = plate_stream(clip)
    interpolation = _FILTERS[node.params["filter"]]

    def read(index, size, cancel):
        pixels = source.sample(index, cancel=cancel, readonly=True).pixels
        return resize_pixels(pixels, size, interpolation)

    return image_clip(ctx, node, clip.project, output, read, lambda: clip_revision(clip),
                      source_key=str(clip.project.frames_dir))


SPEC = NodeSpec("Размер (Resize)", "stack", (IMAGE,), (IMAGE,), (
    number("width", 0, 0, MAX_DIMENSION, "Ширина", " px", special_value_text="Авто"),
    number("height", 0, 0, MAX_DIMENSION, "Высота", " px", special_value_text="Авто"),
    choice("filter", "auto", "Интерполяция", (("Авто", "auto"), ("Ближайший пиксель", "nearest"),
           ("Линейная", "linear"), ("По площади", "area"), ("Бикубическая", "cubic"), ("Lanczos", "lanczos"))),
), group="Изображение")
NODE = NodeType("resize", SPEC, evaluate, runnable=False, order=30)
