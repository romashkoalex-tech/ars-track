"""Geometry shared by the SAM matte workers."""

from math import ceil

import cv2
import numpy as np


def sample_stroke(path, spacing):
    if len(path) <= 1:
        return path
    distance = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    length = distance[-1]
    if length == 0:
        return path[:1]
    positions = np.linspace(0, length, min(48, ceil(length / spacing) + 1))
    return np.column_stack([np.interp(positions, distance, axis) for axis in path.T])


def paint_prompt(labels, path, radius, value):
    points = np.rint(path - .5).astype(np.int32)
    if len(points) > 1:
        cv2.polylines(labels, [points], False, value, max(1, 2 * radius), cv2.LINE_8)
    cv2.circle(labels, tuple(points[0]), radius, value, cv2.FILLED)
    cv2.circle(labels, tuple(points[-1]), radius, value, cv2.FILLED)


def _stroke_path(stroke, scale):
    return (np.asarray(stroke["points"], dtype=np.float32) + .5) * scale


def rasterize_strokes(strokes, size, stage):
    scale = np.asarray(stage, dtype=np.float32) / size
    marks = np.zeros(stage[::-1], dtype=np.uint8)
    for stroke in strokes:
        radius = max(1, round(stroke["radius"] * float(min(scale)))) if stroke["mode"] == "brush" else 0
        paint_prompt(marks, _stroke_path(stroke, scale), radius, 1 if stroke["positive"] else 2)
    return marks


def sam31_anchor_points(points, strokes, size, stage):
    """Convert clicks and thin strokes into consistent, relative point prompts."""
    scale = np.asarray(stage, dtype=np.float32) / size
    clicks = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    positions = [(clicks[:, :2] + .5) * scale]
    labels = [clicks[:, 2].astype(np.int32)]
    lines = [stroke for stroke in strokes if stroke["mode"] == "stroke"]
    for line in lines:
        samples = sample_stroke(_stroke_path(line, scale), max(3., max(stage) / 128))
        positions.append(samples)
        labels.append(np.full(len(samples), int(line["positive"]), dtype=np.int32))
    xy, signs = np.concatenate(positions), np.concatenate(labels)
    if lines and len(xy):
        # Resolve overlapping lines before they reach the point decoder.
        # Brush marks edit the resulting mask without changing the clicks.
        marks = rasterize_strokes(lines, size, stage)
        pixel = np.rint(xy - .5).astype(np.intp).clip(0, np.asarray(stage) - 1)
        painted = marks[pixel[:, 1], pixel[:, 0]]
        keep = (painted == 0) | (painted == np.where(signs, 1, 2))
        xy, signs = xy[keep], signs[keep]
    return (np.clip(xy / stage, 0, 1), signs)
