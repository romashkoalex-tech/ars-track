"""A procedural checkerboard with optional known perspective motion."""

from fractions import Fraction
import math

import cv2
import numpy as np

from ..image_streams import MAX_DIMENSION, image_clip, input_size
from ..node_api import IMAGE, NodeSpec, NodeType, boolean, number


def _displacement(index, first, rate):
    phase = 2. * math.pi * float((index - first) / rate) / 2.5
    sine, cosine = math.sin(phase), 1. - math.cos(phase)
    return np.array(((.08 * sine, .035 * cosine), (.04 * sine, -.035 * cosine),
                     (.08 * sine, -.01 * cosine), (.03 * sine, .065 * cosine)), np.float32)


def evaluate(ctx, node, _inputs):
    timeline = ctx.project
    source_width, source_height = input_size(timeline)
    width, height = node.params["width"] or source_width, node.params["height"] or source_height
    tile = node.params["tile"] or max(2, min(width, height) // 12)
    first = timeline.tracking_range[0]
    rate = Fraction(timeline.fps)

    def read(index, size, _cancel):
        w, h = size
        xs = np.arange(w) * width // (w * tile)
        ys = np.arange(h) * height // (h * tile)
        board = np.where(((ys[:, None] + xs) & 1) != 0, 235, 18).astype(np.uint8)
        if node.params["animate"] and index != first and min(size) > 1:
            scale = np.array((w - 1, h - 1), np.float32)
            quad = np.array(((0, 0), (1, 0), (1, 1), (0, 1)), np.float32)
            warp = cv2.getPerspectiveTransform(quad * scale, (quad + _displacement(index, first, rate)) * scale)
            board = cv2.warpPerspective(board, warp, size, flags=cv2.INTER_LINEAR, borderValue=90)
        return cv2.cvtColor(board, cv2.COLOR_GRAY2RGB)

    return image_clip(ctx, node, timeline, (width, height), read, lambda: "checkerboard-v1")


SPEC = NodeSpec("Шахматная сетка (Checkerboard)", "grid", outputs=(IMAGE,), parameters=(
    number("width", 0, 0, MAX_DIMENSION, "Ширина", " px", special_value_text="Размер шота"),
    number("height", 0, 0, MAX_DIMENSION, "Высота", " px", special_value_text="Размер шота"),
    number("tile", 0, 0, 4096, "Размер клетки", " px", special_value_text="Авто"),
    boolean("animate", False, "Движение перспективы"),
), group="Источники")
NODE = NodeType("checkerboard", SPEC, evaluate, runnable=False, order=30)
