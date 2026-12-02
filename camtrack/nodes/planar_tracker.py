"""Track a planar quadrilateral and optionally replace its texture in the shot."""

from fractions import Fraction

import cv2
import numpy as np

from ..graph_frames import plate_stream
from ..graph_shot import _cache, _stamp
from ..graph_types import Tracks
from ..i18n import Message
from ..image_streams import clip_revision, image_clip
from ..node_api import IMAGE, TRACKS, NodeSpec, NodeType, Port, boolean, number
from ..planar_tracking import track_quad, valid_quad
from ..point_tracks import DEFAULT_RADIUS, PointTrack, Sample
from ..project import report


_CORNERS = (
    ("top_left", "Верхний левый X", "Верхний левый Y", 20., 20.),
    ("top_right", "Верхний правый X", "Верхний правый Y", 80., 20.),
    ("bottom_right", "Нижний правый X", "Нижний правый Y", 80., 80.),
    ("bottom_left", "Нижний левый X", "Нижний левый Y", 20., 80.),
)
CORNER_KEYS = tuple(name for name, *_ in _CORNERS)
_TRACK_NAMES = ("TL", "TR", "BR", "BL")
_UNIT_QUAD = np.float32(((0, 0), (1, 0), (1, 1), (0, 1)))
_TRACK_VERSION = 2


def _corners(params):
    return np.float32([(params[key + "_x"] / 100., params[key + "_y"] / 100.)
                       for key, *_ in _CORNERS])


def _checked_quad(corners):
    if not valid_quad(corners):
        raise ValueError(Message("Укажите выпуклый контур: верхний левый, верхний правый, нижний правый, нижний левый углы."))
    return corners


def picked_corners(corners, reference):
    """Convert the picker’s percentages into one validated graph edit."""
    params = {"reference": reference}
    for (key, *_labels), (x, y) in zip(_CORNERS, corners, strict=True):
        params[key + "_x"] = round(float(x), 2)
        params[key + "_y"] = round(float(y), 2)
    _checked_quad(_corners(params))
    return params


def _valid_cache(value, first, last, reference):
    points = value["quads"]
    return (value["range"] == [first, last] and value["reference"] == reference
            and isinstance(points, dict) and str(reference) in points
            and all(key == str(int(key)) and first <= int(key) <= last
                    and valid_quad(np.asarray(quad, dtype=np.float32)) for key, quad in points.items()))


def _track_samples(clip, quads, reference):
    scale = np.float32(clip.project.image_size) - 1.
    tracks = []
    for corner, name in enumerate(_TRACK_NAMES):
        samples = {}
        for index, quad in quads.items():
            x, y = quad[corner] * scale + .5
            samples[index] = Sample(float(x), float(y), index == reference)
        tracks.append(PointTrack(corner + 1, name, DEFAULT_RADIUS, samples))
    return Tracks(clip, tuple(tracks))


def _insert_clip(image, texture, quad):
    height, width = image.shape[:2]
    left, top = (max(0, int(value) - 2) for value in np.floor(quad.min(axis=0)))
    right, bottom = (min(limit, int(value) + 3)
                     for value, limit in zip(np.ceil(quad.max(axis=0)), (width, height), strict=True))
    if right <= left or bottom <= top:
        return image

    if min(texture.shape[:2]) < 2:
        texture_height, texture_width = texture.shape[:2]
        texture = cv2.resize(texture, (max(2, texture_width), max(2, texture_height)), interpolation=cv2.INTER_NEAREST)
    destination = quad - np.float32((left, top))
    texture_corners = _UNIT_QUAD * (np.float32(texture.shape[1::-1]) - 1.)
    calibration = cv2.getPerspectiveTransform(texture_corners, destination)
    insert = cv2.warpPerspective(texture, calibration, (right - left, bottom - top), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    mask = np.zeros(insert.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(destination).astype(np.int32), 255, lineType=cv2.LINE_AA)
    weights = mask.astype(np.float32) / 255.
    output = image.copy()
    roi = output[top:bottom, left:right]
    cv2.blendLinear(insert, roi, weights, 1. - weights, dst=roi)
    return output


def _outline(image, quad):
    output = image.copy()
    line = np.rint(quad).astype(np.int32)
    width = max(1, round(max(image.shape[:2]) / 960))
    cv2.polylines(output, [line], True, (70, 240, 170), width, cv2.LINE_AA)
    for index, (x, y) in enumerate(line, 1):
        cv2.circle(output, (x, y), 3 * width, (70, 240, 170), -1, cv2.LINE_AA)
        cv2.putText(output, str(index), (x + 5 * width, y - 5 * width), cv2.FONT_HERSHEY_SIMPLEX,
                    .45 * width, (70, 240, 170), width, cv2.LINE_AA)
    return output


def evaluate(ctx, node, inputs):
    clip, insert = inputs["image"], inputs["insert"]
    first, last = clip.project.tracking_range
    reference = node.params["reference"] - 1 if node.params["reference"] else first
    if not first <= reference <= last:
        raise ValueError(Message("Опорный кадр должен быть в диапазоне {0}–{1}.", first + 1, last + 1))
    corners = _checked_quad(_corners(node.params))
    analysis = node.params["analysis_size"]
    key = (clip_revision(clip), reference, corners.tolist(), analysis)
    signature = _stamp(f"planar-track-v{_TRACK_VERSION}", *key)
    legacy = _stamp("planar-track-v1", *key)
    source = plate_stream(clip)

    def compute(_cache_dir):
        quads = track_quad(source, first, last, reference, corners, max_side=analysis,
                           cancel=ctx.cancel, progress=ctx.progress)
        return {"version": _TRACK_VERSION, "range": [first, last], "reference": reference, "quads": quads}

    # Keep old previews available until the user runs the new tracker.
    result = _cache(ctx, node, signature, SPEC.title, compute,
                    valid=lambda value: _valid_cache(value, first, last, reference),
                    aliases=() if ctx.execute else (legacy,))
    geometry_signature = signature if result.get("version") == _TRACK_VERSION else legacy
    quads = {int(index): np.float32(points) for index, points in result["quads"].items()}
    if ctx.execute:
        report(ctx.progress, Message("Планарный трекинг · найдено поз {0} из {1}.", len(quads), last - first + 1))
        if len(quads) < last - first + 1:
            report(ctx.progress, Message("Плоскость потеряна на части кадров. Они останутся без вставки."))

    texture = plate_stream(insert) if insert is not None else None
    if insert is not None:
        insert_first, insert_last = insert.project.tracking_range
        insert_ratio = Fraction(insert.project.fps) / Fraction(clip.project.fps)
    show_outline = node.params["outline"]

    def read(index, size, cancel):
        original = source.sample(index, max_side=max(size), cancel=cancel, readonly=True).pixels
        if index not in quads:
            return original
        quad = quads[index] * (np.float32(size) - 1.)
        if texture is not None:
            insert_index = min(insert_last, insert_first + int((index - first) * insert_ratio))
            picture = texture.sample(insert_index, max_side=max(size), cancel=cancel, readonly=True).pixels
            return _insert_clip(original, picture, quad)
        return _outline(original, quad) if show_outline else original

    def result_revision():
        return _stamp(geometry_signature, clip_revision(insert) if insert is not None else None)

    image = image_clip(ctx, node, clip.project, clip.project.image_size, read, result_revision,
                       source_key=(str(clip.project.frames_dir), str(insert.project.frames_dir) if insert else None))
    return {"image": image, "tracks": _track_samples(clip, quads, reference)}


def _corner_parameters():
    return tuple(parameter for name, xlabel, ylabel, x, y in _CORNERS
                 for parameter in (number(name + "_x", x, 0., 100., xlabel, " %", decimals=2),
                                   number(name + "_y", y, 0., 100., ylabel, " %", decimals=2)))


SPEC = NodeSpec("Планарный трекер", "target", (IMAGE, Port("insert", "Вставка", "image", optional=True)),
                (IMAGE, TRACKS), (
    number("reference", 0, 0, 100_000_000, "Опорный кадр", special_value_text="Первый входной кадр"),
    *_corner_parameters(),
    number("analysis_size", 960, 128, 1920, "Размер анализа", " px", step=32),
    boolean("outline", True, "Показывать контур плоскости"),
), group="Трекинг")
NODE = NodeType("planar_tracker", SPEC, evaluate, order=65)
