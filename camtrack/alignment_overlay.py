"""Draw the same projected origin, axes and ruler on the plate and in the 3D view."""

import math
import numpy as np
from PySide6.QtCore import QLineF, QPointF, Qt
from PySide6.QtGui import QColor, QPen

from .alignment import METERS_PER_UNIT
from .alignment_panel import UNIT_LABELS
from .i18n import tr


def _grid_template():
    # Eight segments per line also follow a distorted plate near its edges.
    knots = np.arange(-12, 13, 3)
    lines = np.empty((25, 8, 2, 2))
    lines[..., 0] = np.arange(-12, 13)[:, None, None]
    lines[..., 1] = np.column_stack([knots[:-1], knots[1:]])
    return np.stack((lines, lines[..., ::-1]))


_GRID = _grid_template()


def draw_ground(painter, alignment, center, radius, project, depth_row, near, light=False):
    """Draw a finite patch of the Z=0 plane with grid lines locked to the scene origin."""
    origin = alignment.origin if alignment else np.zeros(3)
    basis = alignment.basis if alignment else np.eye(3)
    scale = alignment.scale if alignment else 1.
    target = max(radius * scale / 7, 1e-12)
    decade = 10 ** math.floor(math.log10(target))
    step = min((1, 2, 5, 10), key=lambda n: abs(math.log(n * decade / target))) * decade / scale
    mid = np.rint(((np.asarray(center) - origin) @ basis[:2].T) / step)
    lines = (origin + step * ((_GRID + mid) @ basis[:2])).reshape(-1, 2, 3)
    major = np.repeat((mid[:, None] + np.arange(-12, 13)) % 5 == 0, 8)
    depth = lines @ depth_row[:3] + depth_row[3]
    crossing = np.flatnonzero((depth[:, 0] < near) != (depth[:, 1] < near))
    if len(crossing):
        a, b = depth[crossing].T
        t = np.clip((near * 1.001 - a) / (b - a), 0., 1.)[:, None]
        start, end = lines[crossing, 0], lines[crossing, 1]
        lines[crossing, (a >= near).astype(int)] = start + t * (end - start)
    coords, visible = project(lines.reshape(-1, 3))
    segments = coords.reshape(-1, 4)
    visible = visible.reshape(-1, 2).all(axis=1) & (np.abs(segments) < 1e7).all(axis=1)
    ink = 45 if light else 214
    for selected, alpha, width in ((~major, 75, .8), (major, 137, 1.2)):
        painter.setPen(QPen(QColor(ink, ink, ink, alpha), width))
        painter.drawLines([QLineF(*row) for row in segments[visible & selected].tolist()])


def draw_guides(painter, alignment, project):
    def stroke(a, b, color, dashed=False):
        style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
        painter.setPen(QPen(QColor("#aa161616"), 4, style))
        painter.drawLine(a, b)
        painter.setPen(QPen(QColor(color), 2, style))
        painter.drawLine(a, b)

    def caption(at, text, color):
        bounds = painter.fontMetrics().boundingRect(text).adjusted(-3, -1, 3, 1)
        origin = at + QPointF(5, -5)
        painter.fillRect(bounds.translated(origin.toPoint()), QColor("#cc202020"))
        painter.setPen(QColor(color))
        painter.drawText(origin, text)

    positions, visible = project(alignment.guide_points())
    if visible[0]:
        origin = positions[0]
        for index, (letter, color) in enumerate((("X", "#ff7b73"), ("Y", "#8ae58c"), ("Z", "#78b5ff")), 1):
            if visible[index]:
                stroke(origin, positions[index], color)
                caption(positions[index], letter, color)
        caption(origin, "O", "#ffffff")
    if alignment.segment is not None:
        positions, visible = project(alignment.segment)
        if all(visible):
            a, b = positions
            stroke(a, b, "#ffe49b", dashed=True)
            length = float(((alignment.segment[1] - alignment.segment[0]) ** 2).sum() ** .5)
            value = length * alignment.scale / METERS_PER_UNIT[alignment.unit]
            caption((a + b) * .5, f"{value:g} {tr(UNIT_LABELS[alignment.unit])}", "#ffe49b")
