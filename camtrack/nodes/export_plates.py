"""Write the connected footage branch as a PNG sequence."""

import cv2

from ..exporter import _write_image
from ..graph_frames import plate_stream
from ..graph_outputs import write_sequence
from ..node_api import IMAGE, NodeSpec, NodeType
from ..rgb_png_worker import write_original_rgb


def _write_plate(path, value, _metadata):
    bgr = cv2.cvtColor(value.pixels, cv2.COLOR_RGB2BGR)
    _write_image(path, bgr, (cv2.IMWRITE_PNG_COMPRESSION, 2))


def evaluate(ctx, node, inputs):
    clip = inputs["image"]
    metadata = {"space": "processed"} if clip.image_reader is not None else None
    return write_sequence(ctx, node, plate_stream(clip), ".png", "plates.json", "PNG RGB uint8",
                          "Запись футажа · {0} / {1}", _write_plate, metadata=metadata,
                          write_batch=write_original_rgb)


SPEC = NodeSpec("Экспорт футажа", "export", (IMAGE,), group="Вывод")
NODE = NodeType("export_plates", SPEC, evaluate, output=True, order=230,
                family="Запись последовательности", preset="Футаж · RGB PNG")
