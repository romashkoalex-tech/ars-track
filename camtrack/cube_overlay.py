"""Wireframe drawing, picking and world-axis translation shared by all scene views."""

import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPen, QPolygonF

from .scene_cubes import CUBE_EDGES


def squared_distance(a, b):
    delta = a - b
    return delta.x() ** 2 + delta.y() ** 2


class CubeOverlay:
    def __init__(self):
        self.shapes = ()
        self.selected = None
        self.hits = []
        self.handles = []
        self.drag = None

    def set_shapes(self, shapes, selected):
        if selected != self.selected:
            self.drag = None
        self.shapes = tuple((*item, CUBE_EDGES) if len(item) == 3 else item for item in shapes)
        self.selected = selected
        self.reset_hits()

    def reset_hits(self):
        self.hits.clear()
        self.handles.clear()

    def draw(self, painter, project, depth_row):
        if not self.shapes:
            return
        # Depth also resolves selection when one cube covers another on screen.
        ordered = sorted(self.shapes, key=lambda item: item[1][:-4].mean(axis=0) @ depth_row[:3], reverse=True)
        xy, visible = project(np.concatenate([points for _, points, _, _ in ordered]))
        selected_handle = None
        start = 0
        for cube_id, vertices, length, edges in ordered:
            end = start + len(vertices)
            points = xy[start:end]
            front = [ok and max(abs(p.x()), abs(p.y())) < 1e7 for p, ok in zip(points, visible[start:end])]
            start = end
            corners = [(p.x(), p.y()) for p, ok in zip(points[:-4], front) if ok]
            if not corners:
                continue
            selected = self.selected == cube_id
            contour = cv2.convexHull(np.asarray(corners, dtype=np.float32)).reshape(-1, 2)
            polygon = QPolygonF([QPointF(float(x), float(y)) for x, y in contour])
            if selected:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(255, 193, 102, 21))
                painter.drawPolygon(polygon)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            lines = [(points[a], points[b]) for a, b in edges if front[a] and front[b]]
            for color, width in ((QColor(22, 22, 22, 200), 3.7),
                                 (QColor("#ffc16a" if selected else "#81bcff"), 2.1 if selected else 1.4)):
                painter.setPen(QPen(color, width))
                for a, b in lines:
                    painter.drawLine(a, b)
            center = points[-4] if front[-4] else None
            self.hits.append((cube_id, polygon, center))
            if center is not None:
                painter.drawLine(center - QPointF(3, 0), center + QPointF(3, 0))
                painter.drawLine(center - QPointF(0, 3), center + QPointF(0, 3))
                if selected:
                    selected_handle = center, points[-3:], front[-3:], length
        if selected_handle:
            self._draw_handles(painter, *selected_handle)

    def _draw_handles(self, painter, center, ends, visible, length):
        for axis, (end, front, color) in enumerate(zip(ends, visible, ("#ff8379", "#8ee398", "#82b7ff"))):
            if not front:
                continue
            size = math.sqrt(squared_distance(center, end))
            if size < 4:
                continue
            # Keep the handle grabbable for small cubes and inside the panel for large ones.
            factor = min(80., max(28., size)) / size
            tip = center + (end - center) * factor
            painter.setPen(QPen(QColor("#282828"), 4))
            painter.drawLine(center, tip)
            painter.setPen(QPen(QColor(color), 2))
            painter.drawLine(center, tip)
            painter.setBrush(QColor(color))
            painter.drawEllipse(tip, 3.5, 3.5)
            self.handles.append((axis, end - center, length, tip))
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def pick(self, at):
        for cube_id, polygon, center in reversed(self.hits):
            if polygon.containsPoint(at, Qt.FillRule.OddEvenFill) or (center is not None and squared_distance(at, center) < 49.):
                return cube_id
            # A wireframe edge remains pickable just outside its one-pixel outline.
            for i in range(len(polygon)):
                a, b = polygon[i - 1], polygon[i]
                line = b - a
                length_sq = QPointF.dotProduct(line, line)
                if length_sq:
                    t = min(1., max(0., QPointF.dotProduct(at - a, line) / length_sq))
                    if squared_distance(at, a + line * t) < 25.:
                        return cube_id
        return None

    def start_drag(self, at):
        nearest = min(self.handles, key=lambda item: squared_distance(at, item[3]), default=None)
        if nearest is None or squared_distance(at, nearest[3]) > 81.:
            return False
        axis, vector, length, _ = nearest
        self.drag = self.selected, axis, QPointF(at), vector, length
        return True

    def movement(self, at, finish=False):
        obj, axis, start, vector, length = self.drag
        offset = at - start
        distance = QPointF.dotProduct(offset, vector) * length / QPointF.dotProduct(vector, vector)
        if finish:
            self.drag = None
        return obj, axis, distance, finish
