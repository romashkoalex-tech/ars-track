"""Small stroke icons for the application chrome."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from .theme import theme_colors


LINES = {
    "track": (((3, 8), (3, 3), (8, 3)), ((16, 3), (21, 3), (21, 8)),
              ((3, 16), (3, 21), (8, 21)), ((16, 21), (21, 21), (21, 16))),
    "folder": (((3, 6), (9, 6), (11, 8), (21, 8), (21, 19), (3, 19), (3, 6)),),
    "export": (((4, 13), (4, 20), (20, 20), (20, 13)), ((12, 16), (12, 3)),
               ((7, 8), (12, 3), (17, 8))),
    "cube": (((12, 2), (21, 7), (21, 17), (12, 22), (3, 17), (3, 7), (12, 2)),
             ((3, 7), (12, 12), (21, 7)), ((12, 12), (12, 22))),
    "stack": (((2, 8), (12, 3), (22, 8), (12, 13), (2, 8)),
              ((2, 12), (12, 17), (22, 12)), ((2, 16), (12, 21), (22, 16))),
    "fit": (((2, 8), (2, 3), (7, 3)), ((17, 3), (22, 3), (22, 8)),
            ((2, 16), (2, 21), (7, 21)), ((17, 21), (22, 21), (22, 16)),
            ((6, 8), (18, 8), (18, 16), (6, 16), (6, 8))),
    "hand": (((7, 12), (7, 5), (9, 4), (10, 5), (10, 11), (10, 3), (12, 2), (13, 3), (13, 11),
              (13, 5), (15, 4), (16, 5), (16, 11), (16, 7), (18, 6), (19, 7), (19, 15), (17, 21),
              (10, 21), (4, 14), (4, 12), (6, 11), (9, 14)),),
    "prev": (((15, 6), (9, 12), (15, 18)),),
    "next": (((9, 6), (15, 12), (9, 18)),),
    "rewind": (((15, 6), (8, 12), (15, 18), (15, 6)),),
    "play": (((9, 6), (17, 12), (9, 18), (9, 6)),),
    "play-range": (((6, 5), (3, 5), (3, 19), (6, 19)), ((18, 5), (21, 5), (21, 19), (18, 19)),
                   ((10, 8), (16, 12), (10, 16), (10, 8))),
    "pause": (((9, 6), (9, 18)), ((15, 6), (15, 18))),
    "stop": (((8, 8), (16, 8), (16, 16), (8, 16), (8, 8)),),
    "add": (((5, 12), (19, 12)), ((12, 5), (12, 19))),
    "rename": (((4, 20), (5, 15), (16, 4), (20, 8), (9, 19), (4, 20)), ((14, 6), (18, 10))),
}


def icon(name, size=18, color=None):
    palette = theme_colors()
    tint = QColor(color or palette["text"])
    result = QIcon()
    for density in (1, 2):
        pixmap = QPixmap(size * density, size * density)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.scale(size * density / 24, size * density / 24)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(tint, 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))

        def line(*points):
            path = QPainterPath(QPointF(*points[0]))
            for point in points[1:]:
                path.lineTo(QPointF(*point))
            painter.drawPath(path)

        def box(x, y, w, h, radius=1.5):
            painter.drawRoundedRect(QRectF(x, y, w, h), radius, radius)

        for points in LINES.get(name, ()):
            line(*points)
        if name == "film":
            box(2.5, 4, 19, 16, 2.5)
            for x in (7, 17):
                line((x, 4), (x, 20))
            for y in (9.3, 14.7):
                line((2.5, y), (7, y))
                line((17, y), (21.5, y))
            line((10.5, 9), (14.8, 12), (10.5, 15), (10.5, 9))
        elif name == "shot":
            box(2.5, 6, 12.5, 12)
            line((15, 10), (21.5, 6.5), (21.5, 17.5), (15, 14))
        elif name == "split":
            box(2.5, 4.5, 19, 15)
            line((12, 5), (12, 19))
        elif name == "grid":
            box(3, 3, 18, 18)
            line((9, 3), (9, 21))
            line((15, 3), (15, 21))
            line((3, 9), (21, 9))
            line((3, 15), (21, 15))
        elif name == "camera":
            box(2.5, 6.5, 19, 13, 2)
            line((8, 6.5), (9.5, 4), (15, 4), (16.5, 6.5))
            painter.drawEllipse(QPointF(12, 13), 3.5, 3.5)
        elif name == "target":
            painter.drawEllipse(QPointF(12, 12), 6, 6)
            for points in (((12, 2), (12, 6)), ((12, 18), (12, 22)), ((2, 12), (6, 12)), ((18, 12), (22, 12))):
                line(*points)
        elif name == "matte":
            box(3, 3, 18, 18, 3)
            line((12, 7), (12, 17))
            painter.drawArc(QRectF(7, 7, 10, 10), 90 * 16, 180 * 16)
        elif name == "alpha":
            painter.drawEllipse(QPointF(12, 12), 8, 8)
            painter.setBrush(tint)
            painter.drawPie(QRectF(4, 4, 16, 16), 90 * 16, 180 * 16)
        elif name == "splats":
            for x, y, radius in ((12, 12, 2.4), (12, 4, 1), (6, 8, 1), (18, 8, 1),
                                  (6, 16, 1), (18, 16, 1), (12, 20, 1)):
                painter.drawEllipse(QPointF(x, y), radius, radius)
        elif name == "nodes":
            line((8, 12), (12, 12), (12, 6), (16, 6))
            line((12, 12), (12, 18), (16, 18))
            for x, y in ((5.5, 12), (18.5, 6), (18.5, 18)):
                painter.drawEllipse(QPointF(x, y), 2.5, 2.5)
        elif name in ("zoom-in", "zoom-out"):
            painter.drawEllipse(QPointF(10, 10), 6, 6)
            line((14.5, 14.5), (21, 21))
            line((7, 10), (13, 10))
            if name == "zoom-in":
                line((10, 7), (10, 13))
        elif name == "actual":
            box(2.4, 5, 19.2, 14, 2)
            line((6, 10), (8, 8.5), (8, 15))
            line((15, 10), (17, 8.5), (17, 15))
            painter.drawPoint(QPointF(12, 10))
            painter.drawPoint(QPointF(12, 14))
        elif name == "loop":
            painter.drawArc(QRectF(4, 4, 16, 16), 45 * 16, 270 * 16)
            line((15, 8), (19, 8), (19, 4))
        elif name == "log":
            box(5, 3, 14, 18, 2)
            for y in (8, 12, 16):
                line((8.5, y), (15.5, y))
        elif name == "check":
            painter.drawEllipse(QPointF(12, 12), 9.2, 9.2)
            line((8, 12), (11, 15), (16, 9))
        painter.end()
        pixmap.setDevicePixelRatio(density)
        result.addPixmap(pixmap)
    return result
