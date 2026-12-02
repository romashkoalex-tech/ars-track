from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .alignment_overlay import draw_ground, draw_guides
from .camera_gaps import INTERPOLATED_POSE
from .cube_overlay import CubeOverlay, squared_distance
from .i18n import Message, tr
from .solver import project_points
from .theme import theme_colors
from .ui_icons import icon
from .viewport_controls import DisplayMenu, NavigationMenu, PointDisplayMenu, ViewportTools, point_display_style, tool_button


TRACK_COLOR = QColor(238, 238, 238, 225)
HIGH_ERROR = QColor(255, 173, 102, 217)
EXCLUDED = QColor(255, 103, 129, 235)
USER_POINT_COLOR = QColor("#5ad7ff")
VIDEO_SUFFIXES = frozenset((".mov", ".mp4", ".mkv", ".avi", ".mxf", ".webm", ".m4v", ".mpg", ".mpeg", ".mts", ".m2ts", ".wmv"))
BRUSH_COLORS = {"foreground": "#42dbb9", "background": "#ff6f8b", "unknown": "#f3be58"}


@dataclass
class _MatteStrokeGesture:
    kind: str
    radius: int
    points: list[tuple[int, int]]
    button: Qt.MouseButton
    tool: str | None = None


class PlateView(QWidget):
    mask_edited = Signal(object)
    track_chosen = Signal(int, str)
    cube_chosen = Signal(object)
    cube_moved = Signal(int, int, float, bool)
    point_placed = Signal(float, float)
    point_selected = Signal(int)
    matte_point = Signal(int, int, bool)
    matte_prompt_stroke = Signal(str, int, bool, object)
    matte_stroke = Signal(str, int, object)
    planar_corner_changed = Signal(int, float, float, bool)
    video_dropped = Signal(object)
    open_requested = Signal()
    import_requested = Signal()
    zoom_changed = Signal()
    display_changed = Signal(str)
    marker_style_changed = Signal(object)
    resized = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(120, 100)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAcceptDrops(True)
        self.allow_import = True
        self.image = QImage()
        self.source_size = (1, 1)
        self.mask: np.ndarray | None = None
        self.mask_layer = QImage()
        self.frame: dict | None = None
        self.camera: dict | None = None
        self.ignored: set[int] = set()
        self.cube_overlay = CubeOverlay()
        self.show_tracks = True
        self.show_mask = True
        self.point_size = 5
        self.point_shape = "circle"
        self.track_markers_visible = True
        self.mode = "inspect"
        self.pick_reference = False
        self.reference_marks = {}
        self.alignment = None
        self.show_grid = False
        self.grid_center, self.grid_radius = np.zeros(3), 1.
        self.brush_radius = 32
        self.cursor_location: QPointF | None = None
        self._current_stroke: tuple[tuple[int, int], int] | None = None
        self.user_points = []
        self.user_point_radius: int | None = None
        self.spatial_observations = ()
        self.live_frame = None
        self.matte_picking = False
        self.matte_prompt_tool = "points"
        self.matte_prompt_radius = 24
        self.matte_layer = QImage()
        self.matte_points = ()
        self.matte_display = "overlay"
        self.matte_brush = None
        self.matte_brush_radius = 12
        self.matte_strokes = ()
        self._matte_stroke = None
        self._planar_corners = None
        self._planar_armed = None
        self._planar_valid = True
        self._planar_drag = None
        self._manual_scale = None
        self._pan = QPointF()
        self._pan_anchor = None
        self._build_chrome()

    def _build_chrome(self):
        self.drop_zone = QFrame(self, objectName="dropZone")
        column = QVBoxLayout(self.drop_zone)
        column.setContentsMargins(16, 14, 16, 14)
        column.setSpacing(9)
        column.addStretch()
        self.drop_icon = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        column.addWidget(self.drop_icon)
        title = QLabel("Откройте видео или сохранённый проект", objectName="dropTitle",
                       alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        column.addWidget(title)
        hint = QLabel("Перетащите видео в эту область", objectName="muted",
                      alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        column.addWidget(hint)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.empty_import = QPushButton("Импорт видео", objectName="outlinedAccent")
        self.empty_open = QPushButton("Открыть проект", objectName="headerAction")
        self.empty_import.clicked.connect(self.import_requested)
        self.empty_open.clicked.connect(self.open_requested)
        buttons.addWidget(self.empty_import)
        buttons.addWidget(self.empty_open)
        buttons.addStretch()
        column.addLayout(buttons)
        column.addStretch()

        self.navigation = ViewportTools(self)
        self._nav_icons = {}
        for name, title, shortcut_keys, callback in (
            ("zoom-out", "Уменьшить (Ctrl+−)", ("Ctrl+-",), lambda: self.zoom_by(-1)),
            ("zoom-in", "Увеличить (Ctrl++)", ("Ctrl+=", "Ctrl++"), lambda: self.zoom_by(1)),
            ("hand", "Панорамирование (Ctrl+H, средняя кнопка)", ("Ctrl+H",), self._toggle_hand),
            ("fit", "Вписать в окно (Ctrl+0)", ("Ctrl+0",), self.reset_navigation),
            ("actual", "Масштаб 1:1 (Ctrl+1)", ("Ctrl+1",), self.actual_size),
        ):
            control = tool_button(self.navigation, name, None)
            control.setToolTip(title)
            control.setAccessibleName(title)
            control.setCheckable(name == "hand")
            control.clicked.connect(callback)
            self._nav_icons[name] = control
            for sequence in shortcut_keys:
                shortcut = QShortcut(QKeySequence(sequence), self, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
                shortcut.activated.connect(callback)
        self.hand = self._nav_icons["hand"]
        self.hand.toggled.connect(self._sync_cursor)
        self.navigation_menu = NavigationMenu(self.navigation, tuple(self._nav_icons.values()), "Навигация шота")
        self.zoom_label = QLabel(self.navigation, objectName="muted", alignment=Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setMinimumWidth(44)
        self.display_menu = self.display_button = self.marker_menu = None
        self.layout_menu = self.layout_button = None
        self.navigation.hide()
        self.refresh_icons()

    def enable_display_menu(self, choices):
        if self.display_menu is not None:
            return
        self.display_menu = DisplayMenu(choices, self)
        self.display_menu.changed.connect(self.display_changed.emit)
        self.marker_menu = PointDisplayMenu("Маркеры трекинга", "Показывать маркеры", self.display_menu)
        self.marker_menu.set_style(self.tracking_marker_style())
        self.marker_menu.changed.connect(self._change_tracking_markers)
        self.display_menu.addSeparator()
        self.display_menu.addMenu(self.marker_menu)
        self.display_button = self.display_menu.button(self.navigation)
        self._layout_chrome()

    def mount_layout_menu(self, menu):
        self.layout_menu = menu
        self.layout_button = menu.button(self.navigation, glyph="split")
        self._layout_chrome()

    def set_display_mode(self, mode):
        if self.display_menu is not None:
            self.display_menu.set_mode(mode)

    def tracking_marker_style(self):
        return {"size_px": self.point_size, "shape": self.point_shape, "visible": self.track_markers_visible}

    def set_tracking_marker_style(self, value):
        style = point_display_style(value)
        self.track_markers_visible = style["visible"]
        self.set_point_style(style["size_px"], style["shape"])

    def _change_tracking_markers(self, value):
        self.set_tracking_marker_style(value)
        self.marker_style_changed.emit(self.tracking_marker_style())

    def refresh_icons(self):
        self.drop_icon.setPixmap(icon("film", 58, theme_colors()["strong_border"]).pixmap(58, 58))
        self.empty_open.setIcon(icon("folder"))
        self.empty_import.setIcon(icon("film"))
        for name, control in self._nav_icons.items():
            control.setIcon(icon(name, 16))
        self.navigation_menu.refresh_appearance()
        if self.display_menu is not None:
            self.display_menu.refresh_appearance()
            self.marker_menu.refresh_language()
        self._layout_chrome()

    def _layout_chrome(self):
        if not hasattr(self, "navigation"):
            return
        w, h = min(520, self.width() - 20), min(257, self.height() - 20)
        self.drop_zone.setGeometry((self.width() - w) // 2, (self.height() - h) // 2, max(1, w), max(1, h))
        self.drop_zone.setVisible(self.image.isNull() and self.live_frame is None and w >= 260 and h >= 160)
        self.navigation.setVisible((not self.image.isNull() or self.display_button is not None) and self.live_frame is None)
        self.zoom_label.setText(f"{self._source_scale() * self.devicePixelRatioF():.0%}" if not self.image.isNull() else "")
        menus = tuple(button for button in (self.display_button, self.layout_button) if button is not None)
        buttons = (*self._nav_icons.values(), *menus)
        compact = (self.navigation_menu.button, *menus)
        for control in self._nav_icons.values():
            control.setEnabled(not self.image.isNull())
        self.navigation_menu.button.setEnabled(not self.image.isNull())
        self.navigation.setToolTip(self.zoom_label.text())
        self.navigation.arrange(buttons, self.zoom_label, compact_buttons=compact)

    def _toggle_hand(self, *_):
        if self.sender() is not self.hand:
            self.hand.toggle()

    def _sync_cursor(self, *_):
        if self._pan_anchor is not None or self._planar_drag is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self.hand.isChecked():
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self._planar_corners is not None or self.matte_picking or self.matte_brush:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    def _source_scale(self):
        return self._manual_scale or min(self.width() / self.source_size[0], self.height() / self.source_size[1])

    def _bounded_pan(self, point):
        scale = self._source_scale()
        width, height = (edge * scale for edge in self.source_size)
        # Leave part of the footage reachable without snapping the wheel anchor
        # as soon as the zoom makes one axis fit the viewport exactly.
        x = (width + self.width()) * .5 - min(width, self.width(), 48)
        y = (height + self.height()) * .5 - min(height, self.height(), 48)
        return QPointF(min(x, max(-x, point.x())), min(y, max(-y, point.y())))

    def _set_scale(self, scale, anchor=None):
        if self.image.isNull() or self.live_frame is not None:
            return
        anchor = QPointF(self.rect().center()) if anchor is None else anchor
        old = self._letterbox()
        previous = self._source_scale()
        fit = min(self.width() / self.source_size[0], self.height() / self.source_size[1])
        self._manual_scale = min(max(8 / self.devicePixelRatioF(), fit), max(fit * .12, scale))
        center = anchor + (old.center() - anchor) * (self._manual_scale / previous)
        self._pan = self._bounded_pan(center - QPointF(self.width() * .5, self.height() * .5))
        self._navigation_updated()

    def _navigation_updated(self):
        self._layout_chrome()
        self.zoom_changed.emit()
        self.update()

    def zoom_by(self, steps, anchor=None):
        self._set_scale(self._source_scale() * 1.2 ** steps, anchor)

    def reset_navigation(self):
        self._manual_scale = None
        self._pan = QPointF()
        self._pan_anchor = None
        self._sync_cursor()
        self._navigation_updated()

    def actual_size(self):
        self._set_scale(1 / self.devicePixelRatioF())

    def decode_canvas_size(self):
        rect = self._letterbox()
        return max(self.width(), math.ceil(rect.width())), max(self.height(), math.ceil(rect.height()))

    def wheelEvent(self, event):
        if self.image.isNull() or self.live_frame is not None:
            event.ignore()
            return
        steps = event.angleDelta().y() / 120 or event.pixelDelta().y() / 60
        if steps:
            self.zoom_by(steps, event.position())
            event.accept()

    def _drop_file(self, mime):
        if not self.allow_import or not mime.hasUrls():
            return None
        urls = mime.urls()
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        return path if path.suffix.lower() in VIDEO_SUFFIXES and path.is_file() else None

    def _drop_highlight(self, active):
        self.drop_zone.setProperty("dragging", active)
        self.drop_zone.style().unpolish(self.drop_zone)
        self.drop_zone.style().polish(self.drop_zone)
        self.drop_zone.update()
        self.update()

    def dragEnterEvent(self, event):
        if self._drop_file(event.mimeData()) is not None:
            self._drop_highlight(True)
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()

    def dragLeaveEvent(self, event):
        self._drop_highlight(False)
        event.accept()

    def dropEvent(self, event):
        self._drop_highlight(False)
        path = self._drop_file(event.mimeData())
        if path is not None:
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            self.video_dropped.emit(path)

    def set_object_matte(self, alpha, points, mode="overlay", strokes=()) -> None:
        self.matte_layer = QImage()
        self.matte_points = points
        self.matte_display = mode
        self.matte_strokes = strokes
        if alpha is not None:
            height, width = alpha.shape
            if mode == "alpha":
                gray = np.rint(alpha.astype(np.float32) * (255 / 65535)).astype(np.uint8)
                self.matte_layer = QImage(gray.data, width, height, gray.strides[0], QImage.Format.Format_Grayscale8).copy()
            else:
                if mode == "overlay":
                    pixels = np.full((height, width, 4), (45, 209, 185, 0), dtype=np.uint8)
                    pixels[:, :, 3] = np.rint(alpha.astype(np.float32) * (125 / 65535)).astype(np.uint8)
                else:
                    image = self.image.scaled(width, height, Qt.AspectRatioMode.IgnoreAspectRatio,
                                              Qt.TransformationMode.SmoothTransformation).convertToFormat(QImage.Format.Format_RGBA8888)
                    pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(height, width, 4).copy()
                    color = 255 if mode == "white" else 0
                    weight = alpha.astype(np.float32)[:, :, None] / 65535
                    pixels[:, :, :3] = np.rint(pixels[:, :, :3] * weight + color * (1 - weight)).astype(np.uint8)
                    pixels[:, :, 3] = 255
                self.matte_layer = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGBA8888).copy()
        self.update()

    def set_matte_guides(self, points, strokes):
        if (self.matte_points, self.matte_strokes) != (points, strokes):
            self.matte_points, self.matte_strokes = points, strokes
            self.update()

    def set_matte_tools(self, picking, prompt_tool, prompt_radius, trimap_tool, trimap_radius):
        previous = (self.matte_picking, self.matte_prompt_tool, self.matte_prompt_radius,
                    self.matte_brush, self.matte_brush_radius)
        if previous != (picking, prompt_tool, prompt_radius, trimap_tool, trimap_radius):
            self.matte_picking, self.matte_prompt_tool, self.matte_prompt_radius = picking, prompt_tool, prompt_radius
            self.matte_brush, self.matte_brush_radius = trimap_tool, trimap_radius
            self._matte_stroke = None
            self._sync_cursor()
            self.update()

    def set_planar_corners(self, corners, armed=None, valid=True):
        """Show four editable corner slots in frame percentages, or hide them with None."""
        if corners is None:
            armed, valid = None, True
        else:
            corners = tuple(None if corner is None else tuple(corner) for corner in corners)
        if (corners, armed, valid) == (self._planar_corners, self._planar_armed, self._planar_valid):
            return
        if corners is None:
            self._planar_drag = None
        elif self._planar_corners is None:
            self._current_stroke = self._matte_stroke = None
            self.cube_overlay.drag = None
        self._planar_corners = corners
        self._planar_armed = armed
        self._planar_valid = valid
        self._sync_cursor()
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(940, 540)

    def set_content(
        self, image: QImage, mask: np.ndarray | None, frame: dict | None, camera: dict | None,
        ignored: set[int], source_size=None,
    ) -> None:
        size = source_size or (max(1, image.width()), max(1, image.height()))
        layout_changed = size != self.source_size or image.isNull() != self.image.isNull()
        mask_changed = mask is not None or self.mask is not None
        self._current_stroke = None
        self._matte_stroke = None
        self.image = image
        self.source_size = size
        self.mask = mask
        self.frame = frame
        self.camera = camera
        self.ignored = ignored
        if mask_changed:
            self._make_mask_layer()
        if layout_changed:
            if self._planar_drag is not None:
                self._planar_drag = None
                self._sync_cursor()
            self._layout_chrome()
        self.update()

    def _make_mask_layer(self) -> None:
        self.mask_layer = QImage()
        if self.mask is None:
            return
        height, width = self.mask.shape
        factor = min(1.0, 1280 / max(width, height))
        if factor < 1:
            width = max(1, round(width * factor))
            height = max(1, round(height * factor))
            mask = cv2.resize(self.mask, (width, height), interpolation=cv2.INTER_NEAREST)
        else:
            mask = self.mask
        if np.all(mask == 255):
            return
        overlay = np.full((height, width, 4), (255, 62, 92, 0), dtype=np.uint8)
        overlay[..., 3] = np.where(mask < 128, 110, 0)
        self.mask_layer = QImage(
            overlay.data, width, height, overlay.strides[0], QImage.Format.Format_RGBA8888,
        ).copy()

    def _letterbox(self) -> QRectF:
        if self.image.isNull():
            return QRectF(self.rect())
        width, height = self.source_size
        factor = self._source_scale()
        width *= factor
        height *= factor
        return QRectF((self.width() - width) * 0.5 + self._pan.x(),
                      (self.height() - height) * 0.5 + self._pan.y(), width, height)

    def _plot(self, rect: QRectF, x: float, y: float) -> QPointF:
        return QPointF(
            rect.x() + x * rect.width() / self.source_size[0],
            rect.y() + y * rect.height() / self.source_size[1],
        )

    def _to_source(self, position: QPointF, rect: QRectF) -> tuple[int, int]:
        width, height = self.source_size
        x = math.floor((position.x() - rect.x()) * width / rect.width())
        y = math.floor((position.y() - rect.y()) * height / rect.height())
        return min(width - 1, max(0, x)), min(height - 1, max(0, y))

    def _planar_points(self, rect):
        width, height = self.source_size
        return tuple(None if corner is None else self._plot(rect, .5 + corner[0] / 100. * (width - 1),
                                                             .5 + corner[1] / 100. * (height - 1))
                     for corner in self._planar_corners)

    def _place_planar_corner(self, index, pos, rect, *, final):
        if rect.isEmpty():
            return
        width, height = self.source_size

        def percent(offset, extent, pixels):
            # Zero and 100 percent are centred on the first and last source pixels.
            coordinate = (offset / extent * pixels - .5) / max(1, pixels - 1)
            return round(100. * min(1., max(0., coordinate)), 2) if pixels > 1 else 0.

        corner = (percent(pos.x() - rect.left(), rect.width(), width),
                  percent(pos.y() - rect.top(), rect.height(), height))
        if corner != self._planar_corners[index]:
            corners = list(self._planar_corners)
            corners[index] = corner
            self._planar_corners = tuple(corners)
        elif not final:
            return
        self.planar_corner_changed.emit(index, *corner, final)
        self.update()

    def _draw_user_points(self, painter: QPainter, rect: QRectF):
        scale = rect.width() / self.source_size[0]
        for track, sample, selected in self.user_points:
            point = self._plot(rect, sample.x, sample.y)
            marker = QRectF(point.x() - 4, point.y() - 4, 8, 8)
            draw = painter.drawRect if sample.manual else painter.drawEllipse
            painter.setPen(QPen(QColor("#151515"), 3.5))
            draw(marker)
            painter.setPen(QPen(USER_POINT_COLOR, 1.6 if selected else 1.))
            draw(marker)
            if selected:
                r = (track.radius + .5) * scale
                painter.setPen(QPen(USER_POINT_COLOR, 1.2, Qt.PenStyle.DashLine))
                painter.drawRect(QRectF(point.x() - r, point.y() - r, 2 * r, 2 * r))
        if self.user_point_radius is not None and self.cursor_location and rect.contains(self.cursor_location):
            point = self.cursor_location
            r = (self.user_point_radius + .5) * scale
            painter.setPen(QPen(USER_POINT_COLOR, 1.2, Qt.PenStyle.DashLine))
            painter.drawRect(QRectF(point.x() - r, point.y() - r, 2 * r, 2 * r))

    def _visible_tracks(self) -> list:
        if not self.frame:
            return []
        points = self.frame["observations"]
        stride = max(1, math.ceil(len(points) / 850))
        if stride == 1:
            visible = points
        elif not self.ignored and not self.reference_marks:
            visible = points[::stride]
        else:
            visible = [point for index, point in enumerate(points)
                       if index % stride == 0 or point[0] in self.ignored or point[0] in self.reference_marks]
        return [*visible, *self.spatial_observations] if self.spatial_observations else visible

    def set_point_style(self, size_px: int, shape: str) -> None:
        self.point_size = size_px
        self.point_shape = shape
        if self.marker_menu is not None:
            self.marker_menu.set_style(self.tracking_marker_style())
        self.update()

    def _marker_images(self, dpr):
        key = (self.point_size, self.point_shape, dpr)
        if getattr(self, "_stamp_key", None) == key:
            return self._stamps
        radius = self.point_size / 2
        arm = max(radius, 3.0)
        width = math.ceil((2 * arm + 5) * dpr)
        c = width / (2 * dpr)
        stamps = []
        for color in (TRACK_COLOR, HIGH_ERROR, EXCLUDED, USER_POINT_COLOR):
            stamp = QImage(width, width, QImage.Format.Format_ARGB32_Premultiplied)
            stamp.setDevicePixelRatio(dpr)
            stamp.fill(Qt.GlobalColor.transparent)
            brush = QPainter(stamp)
            brush.setRenderHint(QPainter.RenderHint.Antialiasing)
            path = QPainterPath()
            if color == EXCLUDED:
                path.moveTo(c - arm, c - arm)
                path.lineTo(c + arm, c + arm)
                path.moveTo(c - arm, c + arm)
                path.lineTo(c + arm, c - arm)
            elif self.point_shape == "square":
                path.addRect(c - radius, c - radius, self.point_size, self.point_size)
            elif self.point_shape == "diamond":
                path.moveTo(c, c - radius)
                path.lineTo(c + radius, c)
                path.lineTo(c, c + radius)
                path.lineTo(c - radius, c)
                path.closeSubpath()
            else:
                path.addEllipse(QPointF(c, c), radius, radius)
            brush.setPen(QPen(QColor(18, 18, 18, 160), 2.7))
            brush.drawPath(path)
            brush.setPen(QPen(color, 1.2))
            brush.drawPath(path)
            brush.end()
            stamps.append(stamp)
        self._stamp_key, self._stamps = key, (stamps, QPointF(c, c))
        return self._stamps

    def _draw_tracks(self, painter: QPainter, rect: QRectF) -> None:
        stamps, offset = self._marker_images(painter.device().devicePixelRatioF())
        sx, sy = rect.width() / self.source_size[0], rect.height() / self.source_size[1]
        left, top = rect.x() - offset.x(), rect.y() - offset.y()
        for point_id, x, y, error in self._visible_tracks():
            kind = 3 if point_id < 0 else 2 if point_id in self.ignored else int(error >= 2)
            painter.drawImage(QPointF(left + sx * x, top + sy * y), stamps[kind])

    def _draw_live(self, painter):
        image, packet = self.live_frame
        source = self.source_size if packet.png is None else (image.width(), image.height())
        width, height = source
        factor = min(self.width() / width, self.height() / height)
        w, h = width * factor, height * factor
        rect = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        painter.setClipRect(rect)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        stamps, offset = self._marker_images(painter.device().devicePixelRatioF())
        for x, y in packet.points:
            point = self._plot(rect, x, y)
            painter.drawImage(point - offset, stamps[3])
            if packet.radius is not None:
                painter.setPen(QPen(USER_POINT_COLOR, 1.2, Qt.PenStyle.DashLine))
                rx = packet.radius * w / self.source_size[0]
                ry = packet.radius * h / self.source_size[1]
                painter.drawRect(QRectF(point.x() - rx, point.y() - ry, 2 * rx, 2 * ry))
        title = packet.caption.render() if isinstance(packet.caption, Message) else packet.caption
        text = tr("Кадр {0} · {1}", packet.index + 1, title)
        metrics = painter.fontMetrics()
        text_width = metrics.horizontalAdvance(text) + 5
        badge = QRectF(rect.x() + 7, rect.y() + 7,
                       max(0., min(text_width + 16, w - 14)), metrics.height() + 8)
        painter.fillRect(badge, QColor(25, 25, 25, 224))
        painter.setPen(QColor("#f5f5f5"))
        space = max(0, int(badge.width() - 16))
        if space < text_width:
            text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, space)
        painter.drawText(badge.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter, text)

    def _draw_matte_strokes(self, painter, rect):
        strokes = self.matte_strokes
        gesture = self._matte_stroke
        if gesture is not None:
            strokes = (*strokes, (gesture.kind, gesture.radius, gesture.points))
        scale = self._source_scale()
        for kind, radius, points in strokes:
            if not points:
                continue
            ink = QColor(BRUSH_COLORS[kind])
            ink.setAlpha(120)
            at = self._plot(rect, points[0][0] + .5, points[0][1] + .5)
            path = QPainterPath(at)
            for x, y in points[1:]:
                path.lineTo(self._plot(rect, x + .5, y + .5))
            painter.setPen(QPen(ink, max(1, 2 * radius * scale) if radius else 3, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            if len(points) == 1:
                painter.drawPoint(at)
            else:
                painter.drawPath(path)
        cursor_brush = self.matte_brush
        radius = self.matte_brush_radius
        if self.matte_picking and self.matte_prompt_tool == "brush":
            cursor_brush = gesture.kind if gesture is not None else "foreground"
            radius = self.matte_prompt_radius
        if cursor_brush and self.cursor_location and rect.contains(self.cursor_location) and not self.hand.isChecked():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(BRUSH_COLORS[cursor_brush]), 1, Qt.PenStyle.DashLine))
            size = radius * scale
            painter.drawEllipse(self.cursor_location, size, size)

    def _draw_planar_corners(self, painter, rect, colors):
        points = self._planar_points(rect)
        invalid = not self._planar_valid and all(point is not None for point in points)
        tint = QColor(colors["chart_gap" if invalid else "primary"])
        dark = QColor("#141414")
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        for index, point in enumerate(points):
            previous = points[index - 1]
            if point is not None and previous is not None:
                path.moveTo(previous)
                path.lineTo(point)
        painter.setPen(QPen(dark, 4.))
        painter.drawPath(path)
        painter.setPen(QPen(tint, 2., Qt.PenStyle.DashLine if invalid else Qt.PenStyle.SolidLine))
        painter.drawPath(path)

        # Corner numbers remain readable on the first and last image pixels.
        painter.setClipping(False)
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        label_color = dark if tint.lightness() > 127 else QColor("#ffffff")
        active = self._planar_drag[0] if self._planar_drag is not None else self._planar_armed
        for index, point in enumerate(points):
            if point is None:
                continue
            if index == active:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(colors["selected"]), 2.))
                painter.drawEllipse(point, 12., 12.)
            marker = QRectF(point.x() - 9., point.y() - 9., 18., 18.)
            painter.setBrush(tint)
            painter.setPen(QPen(dark, 1.5))
            painter.drawEllipse(marker)
            painter.setPen(label_color)
            painter.drawText(marker, Qt.AlignmentFlag.AlignCenter, str(index + 1))
        painter.restore()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        self.cube_overlay.reset_hits()
        colors = theme_colors()
        painter.fillRect(self.rect(), QColor(colors["canvas"]))
        if self.live_frame is not None:
            self._draw_live(painter)
            return
        if self.image.isNull():
            if self.drop_zone.isHidden():
                painter.setPen(QColor(colors["muted"]))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr("Перетащите видео в эту область"))
            return
        rect = self._letterbox()
        painter.setClipRect(rect)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,
                              self._source_scale() * self.devicePixelRatioF() < 1.05)
        if self._planar_corners is not None:
            painter.drawImage(rect, self.image)
            self._draw_planar_corners(painter, rect, colors)
            return
        if self.matte_display != "overlay" and not self.matte_layer.isNull():
            painter.drawImage(rect, self.matte_layer)
            if self.matte_brush or self.matte_strokes:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                self._draw_matte_strokes(painter, rect)
            return
        painter.drawImage(rect, self.image)
        if self.show_grid and self.frame and self.camera and self.frame["world_from_camera"] is not None:
            pose = self.frame["world_from_camera"]
            def grid_projection(xyz):
                xy, visible = project_points(self.camera, pose, xyz)
                scale = (rect.width() / self.source_size[0], rect.height() / self.source_size[1])
                return xy * scale + (rect.x(), rect.y()), visible
            draw_ground(painter, self.alignment, self.grid_center, self.grid_radius, grid_projection,
                        np.linalg.inv(pose)[2], max(1.1e-6, self.grid_radius * .005))
        if (self.show_mask or self.mode in {"mask", "erase"}) and not self.mask_layer.isNull():
            painter.drawImage(rect, self.mask_layer)
        if not self.matte_layer.isNull():
            painter.drawImage(rect, self.matte_layer)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if (self.show_tracks and self.track_markers_visible) or self.pick_reference or self.mode == "exclude":
            self._draw_tracks(painter, rect)
        if self.frame and self.camera and self.frame["world_from_camera"] is not None:
            if self.alignment or self.cube_overlay.shapes:
                def project(xyz):
                    xy, visible = project_points(self.camera, self.frame["world_from_camera"], xyz)
                    return [self._plot(rect, *point) for point in xy], visible
                if self.alignment:
                    draw_guides(painter, self.alignment, project)
                if self.cube_overlay.shapes:
                    self.cube_overlay.draw(painter, project, np.linalg.inv(self.frame["world_from_camera"])[2])
            if self.reference_marks:
                for point_id, x, y, _ in self._visible_tracks():
                    if point_id in self.reference_marks:
                        at = self._plot(rect, x, y)
                        painter.setPen(QPen(QColor("#181818"), 4))
                        painter.drawEllipse(at, 7, 7)
                        painter.setPen(QPen(QColor("#ffe49b"), 2))
                        painter.drawEllipse(at, 7, 7)
                        painter.drawText(at + QPointF(8, 12), self.reference_marks[point_id])
        if self.cursor_location and self.mode in {"mask", "erase"} and rect.contains(self.cursor_location):
            radius = self.brush_radius * rect.width() / self.source_size[0]
            painter.setPen(QPen(Qt.GlobalColor.white, 1, Qt.PenStyle.DashLine))
            painter.drawEllipse(self.cursor_location, radius, radius)
        if (self.user_points and self.track_markers_visible) or self.user_point_radius is not None:
            self._draw_user_points(painter, rect)
        for x, y, positive in self.matte_points:
            at = self._plot(rect, x + .5, y + .5)
            painter.setPen(QPen(QColor("#111111"), 2))
            painter.setBrush(QColor("#47e6cb" if positive else "#ff7897"))
            painter.drawEllipse(at, 6, 6)
            painter.drawLine(at + QPointF(-3, 0), at + QPointF(3, 0))
            if positive:
                painter.drawLine(at + QPointF(0, -3), at + QPointF(0, 3))
        if self.matte_brush or self.matte_picking or self.matte_strokes:
            self._draw_matte_strokes(painter, rect)
        if self.drop_zone.property("dragging"):
            painter.setClipping(False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(colors["primary"]), 2, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(3, 3, -3, -3), 6, 6)

    def _paint_at(self, previous: tuple[int, int], current: tuple[int, int], value: int) -> None:
        if self.mask is None:
            self.mask = np.full(self.source_size[::-1], 255, dtype=np.uint8)
        cv2.line(self.mask, previous, current, value, self.brush_radius * 2)
        cv2.circle(self.mask, current, self.brush_radius, value, -1)
        self._make_mask_layer()
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        rect = self._letterbox()
        if self.live_frame is not None or self.image.isNull():
            return
        if (event.button() == Qt.MouseButton.MiddleButton
                or (self.hand.isChecked() and event.button() == Qt.MouseButton.LeftButton)):
            self._matte_stroke = None
            self._planar_drag = None
            self._pan_anchor = event.position()
            self._sync_cursor()
            event.accept()
            return
        if self._planar_corners is not None:
            pos = event.position()
            inside = rect.left() <= pos.x() < rect.right() and rect.top() <= pos.y() < rect.bottom()
            if inside and event.button() == Qt.MouseButton.LeftButton:
                if self._planar_armed is not None:
                    index, self._planar_armed = self._planar_armed, None
                    self._place_planar_corner(index, pos, rect, final=True)
                else:
                    points = self._planar_points(rect)
                    nearest = min((index for index, point in enumerate(points) if point is not None),
                                  key=lambda index: squared_distance(points[index], pos), default=None)
                    if nearest is not None and squared_distance(points[nearest], pos) <= 12. ** 2:
                        self._planar_drag = nearest, points[nearest] - pos
                        self._sync_cursor()
                        self.update()
            event.accept()
            return
        if not rect.contains(event.position()):
            return
        if self.matte_brush and event.button() == Qt.MouseButton.LeftButton:
            self._matte_stroke = _MatteStrokeGesture(self.matte_brush, self.matte_brush_radius,
                                                   [self._to_source(event.position(), rect)], event.button())
            self.update()
            event.accept()
            return
        if self.matte_picking and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            point = self._to_source(event.position(), rect)
            positive = event.button() == Qt.MouseButton.LeftButton
            tool = self.matte_prompt_tool
            if tool == "points":
                self.matte_point.emit(*point, positive)
            elif self._matte_stroke is None:
                kind = "foreground" if positive else "background"
                radius = self.matte_prompt_radius if tool == "brush" else 0
                self._matte_stroke = _MatteStrokeGesture(kind, radius, [point], event.button(), tool)
                self.update()
            event.accept()
            return
        if self.user_point_radius is not None and event.button() == Qt.MouseButton.LeftButton:
            position = event.position()
            self.point_placed.emit((position.x() - rect.x()) * self.source_size[0] / rect.width(),
                                   (position.y() - rect.y()) * self.source_size[1] / rect.height())
            return
        if self.mode in {"mask", "erase"}:
            if event.button() in {Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton}:
                current = self._to_source(event.position(), rect)
                value = 255 if self.mode == "erase" or event.button() == Qt.MouseButton.RightButton else 0
                self._current_stroke = (current, value)
                self._paint_at(current, current, value)
        elif (self.pick_reference or self.mode == "exclude") and event.button() == Qt.MouseButton.LeftButton:
            best_id, best_distance = None, 14.0
            for point_id, x, y, _ in self._visible_tracks():
                if self.pick_reference and point_id in self.ignored:
                    continue
                if not self.pick_reference and point_id < 0:
                    continue
                distance = self._plot(rect, x, y) - event.position()
                length = math.hypot(distance.x(), distance.y())
                if length < best_distance or (point_id < 0 and length == best_distance):
                    best_distance, best_id = length, point_id
            if best_id is not None:
                self.track_chosen.emit(best_id, "reference" if self.pick_reference else self.mode)
        elif self.mode == "inspect" and event.button() == Qt.MouseButton.LeftButton:
            if self.user_points:
                nearest, distance = None, 12.
                for track, sample, _ in self.user_points:
                    delta = self._plot(rect, sample.x, sample.y) - event.position()
                    length = math.hypot(delta.x(), delta.y())
                    if length < distance:
                        nearest, distance = track.id, length
                if nearest is not None:
                    self.point_selected.emit(nearest)
                    return
            if self.cube_overlay.start_drag(event.position()):
                self.cube_chosen.emit(self.cube_overlay.selected)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            else:
                cube_id = self.cube_overlay.pick(event.position())
                if cube_id is not None or self.cube_overlay.selected is not None:
                    self.cube_chosen.emit(cube_id)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self.cursor_location = event.position()
        if self._pan_anchor is not None:
            self._pan = self._bounded_pan(self._pan + event.position() - self._pan_anchor)
            self._pan_anchor = event.position()
            self.update()
            return
        if self._planar_corners is not None:
            if self._planar_drag is not None:
                index, offset = self._planar_drag
                self._place_planar_corner(index, event.position() + offset, self._letterbox(), final=False)
            event.accept()
            return
        if self._matte_stroke is not None:
            points = self._matte_stroke.points
            point = self._to_source(event.position(), self._letterbox())
            if points[-1] != point:
                points.append(point)
            self.update()
            return
        if self.cube_overlay.drag:
            self.cube_moved.emit(*self.cube_overlay.movement(event.position()))
            return
        if self._current_stroke:
            previous, value = self._current_stroke
            current = self._to_source(event.position(), self._letterbox())
            if current != previous:
                self._paint_at(previous, current, value)
                self._current_stroke = (current, value)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._pan_anchor is not None:
            self._pan = self._bounded_pan(self._pan + event.position() - self._pan_anchor)
            self._pan_anchor = None
            self._sync_cursor()
            self.update()
            return
        if self._planar_corners is not None:
            if self._planar_drag is not None and event.button() == Qt.MouseButton.LeftButton:
                index, offset = self._planar_drag
                self._planar_drag = None
                self._sync_cursor()
                self._place_planar_corner(index, event.position() + offset, self._letterbox(), final=True)
            event.accept()
            return
        gesture = self._matte_stroke
        if gesture is not None and event.button() == gesture.button:
            end = self._to_source(event.position(), self._letterbox())
            if end != gesture.points[-1]:
                gesture.points.append(end)
            self._matte_stroke = None
            points = tuple(gesture.points)
            if gesture.tool is None:
                self.matte_stroke.emit(gesture.kind, gesture.radius, points)
            else:
                self.matte_prompt_stroke.emit(gesture.tool, gesture.radius, gesture.kind == "foreground", points)
            self.update()
            event.accept()
            return
        if self.cube_overlay.drag:
            self.unsetCursor()
            self.cube_moved.emit(*self.cube_overlay.movement(event.position(), finish=True))
            return
        if self._current_stroke:
            self._current_stroke = None
            self.mask_edited.emit(self.mask)

    def leaveEvent(self, event) -> None:
        self.cursor_location = None
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._pan = self._bounded_pan(self._pan)
        self._layout_chrome()
        self.resized.emit()


class ErrorTimeline(QWidget):
    frame_clicked = Signal(int)
    scrub_started = Signal()
    scrub_finished = Signal()
    ruler_height = 19

    def __init__(self) -> None:
        super().__init__()
        self.frames: list[dict] = []
        self.selected = 0
        self.tracking_range: tuple[int, int] | None = None
        self.playback_range: tuple[int, int] | None = None
        self.scale = 2.0
        self.duration = 0.
        self._chart_key = None
        self._chart = QPixmap()
        self._slider = None
        self._dragging = False
        self.setMinimumHeight(72)
        self.setMaximumHeight(83)
        self.setToolTip("Полоса сверху отмечает выбранный диапазон. Высота столбца показывает P95. Красный столбец "
                        "означает пропуск в расчёте. Короткая отметка внизу означает интерполированную позу.")

    def bind_slider(self, slider):
        self._slider = slider
        self._chart_key = None
        self.update()

    def _axis(self):
        if self._slider is not None and self._slider.width() > 1:
            return self._slider.track_span()
        half = self.width() / max(1, len(self.frames)) / 2
        return half, self.width() - half

    def _marker(self, index, axis):
        return axis[0] + index * (axis[1] - axis[0]) / max(1, len(self.frames) - 1)

    def set_frames(self, frames: list[dict]) -> None:
        self.frames = frames
        self.duration = 0.
        if len(frames) > 1:
            end = frames[-1].get("plate_time_seconds", frames[-1].get("time_seconds", 0.))
            if end > 0:
                self.duration = end * len(frames) / (len(frames) - 1)
        errors = [frame["p95_error_px"] for frame in frames if frame.get("p95_error_px") is not None]
        self.scale = max(2.0, float(np.percentile(errors, 95))) if errors else 2.0
        self._chart_key = None
        self.update()

    def set_selected(self, index: int) -> None:
        if self.selected == index:
            return
        old = self.selected
        self.selected = index
        if self.frames:
            axis = self._axis()
            for frame in (old, index):
                self.update(math.floor(self._marker(frame, axis)) - 2, 0, 5, self.height())

    def set_tracking_range(self, bounds: tuple[int, int]) -> None:
        if self.tracking_range == bounds:
            return
        self.tracking_range = bounds
        self._chart_key = None
        self.update()

    def set_playback_range(self, bounds: tuple[int, int] | None) -> None:
        if self.playback_range != bounds:
            self.playback_range = bounds
            self.update()

    def _draw_bars(self, painter, colors, axis):
        height = self.height()
        top = self.ruler_height
        chart_height = height - top
        step = abs(axis[1] - axis[0]) / max(1, len(self.frames) - 1)
        group = max(1, math.ceil(1 / max(step, 1e-12)))
        for index in range(0, len(self.frames), group):
            rows = [frame for frame in self.frames[index:index + group] if "world_from_camera" in frame]
            end = min(index + group, len(self.frames)) - 1
            x = min(self._marker(index, axis), self._marker(end, axis)) - step / 2
            if not rows:
                fill_height, color = 4, QColor(colors["border"])
            elif any(frame["world_from_camera"] is None for frame in rows):
                fill_height, color = chart_height, QColor(colors["chart_gap"])
            else:
                value = max(frame.get("p95_error_px") or 0 for frame in rows)
                fill_height = max(4, min(chart_height - 2, (chart_height - 2) * value / self.scale))
                color = QColor(colors["chart_bar" if value <= 2 else "chart_high"])
            width = max(1, (end - index + 1) * step - 0.6)
            painter.fillRect(QRectF(x, height - fill_height, width, fill_height), color)
            if any(frame.get("pose_source") == INTERPOLATED_POSE for frame in rows):
                painter.fillRect(QRectF(x, height - 3, width, 3), QColor(colors["chart_range"]))
        if self.tracking_range:
            first, last = self.tracking_range
            start, end = sorted((self._marker(first, axis), self._marker(last, axis)))
            left, right = max(0, start - step / 2), min(self.width(), end + step / 2)
            shade = QColor(colors["chart_shade"])
            painter.fillRect(QRectF(0, top, left, chart_height), shade)
            painter.fillRect(QRectF(right, top, self.width() - right, chart_height), shade)
            painter.fillRect(QRectF(left, top, right - left, 3), QColor(colors["chart_range"]))

    def _draw_ruler(self, painter, colors, axis):
        if self.duration <= 0:
            return
        width, height = self.width(), self.ruler_height
        painter.fillRect(0, 0, width, height, QColor(colors["surface"]))
        interval = max(self.duration / len(self.frames), self.duration * 77 / max(width, 1))
        magnitude = 10 ** math.floor(math.log10(interval))
        step = next((magnitude * factor for factor in (1, 2, 5) if magnitude * factor >= interval), magnitude * 10)
        subdivisions = 5
        for i in range(math.floor(self.duration * subdivisions / step) + 1):
            seconds = i * step / subdivisions
            frame = seconds * len(self.frames) / self.duration
            x = self._marker(frame, axis)
            if not 0 <= x < width:
                continue
            major = i % subdivisions == 0
            painter.setPen(QColor(colors["strong_border" if major else "border"]))
            painter.drawLine(QPointF(x, height - (7 if major else 4)), QPointF(x, height))
            if major:
                stamp = self._tick_time(seconds, step)
                if x + 3 + painter.fontMetrics().horizontalAdvance(stamp) < width:
                    painter.setPen(QColor(colors["text"]))
                    painter.drawText(QPointF(x + 3, height - 5), stamp)

    @staticmethod
    def _tick_time(seconds, step):
        precision = max(0, -math.floor(math.log10(step)))
        ticks = round(seconds * (10 ** precision))
        whole, fraction = divmod(ticks, 10 ** precision)
        minutes, seconds = divmod(whole, 60)
        hours, minutes = divmod(minutes, 60)
        stamp = f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:d}:{seconds:02d}"
        return stamp + (f".{fraction:0{precision}d}" if precision else "")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        colors = theme_colors()
        dpr = self.devicePixelRatioF()
        axis = self._axis()
        key = (self.width(), self.height(), dpr, colors["base"], axis)
        if key != self._chart_key:
            self._chart = QPixmap(math.ceil(self.width() * dpr), math.ceil(self.height() * dpr))
            self._chart.setDevicePixelRatio(dpr)
            self._chart.fill(QColor(colors["base"]))
            if self.frames:
                brush = QPainter(self._chart)
                self._draw_ruler(brush, colors, axis)
                self._draw_bars(brush, colors, axis)
                brush.end()
            self._chart_key = key
        painter.drawPixmap(0, 0, self._chart)
        if not self.frames:
            return
        if self.playback_range is not None:
            start, end = (self._marker(frame, axis) for frame in self.playback_range)
            edge = self.height() - 2
            painter.setPen(QPen(QColor(colors["primary"]), 2))
            painter.drawLine(QPointF(start, edge), QPointF(end, edge))
            for x in (start, end):
                painter.drawLine(QPointF(x, edge - 7), QPointF(x, edge))
        marker = self._marker(self.selected, axis)
        painter.setPen(QPen(QColor(colors["strong"]), 1.5))
        painter.drawLine(QPointF(marker, self.ruler_height - 4), QPointF(marker, self.height()))

    def _select(self, event: QMouseEvent) -> None:
        if self.frames:
            left, right = self._axis()
            fraction = (event.position().x() - left) / (right - left) if right != left else 0.
            frame = round(min(1., max(0., fraction)) * (len(self.frames) - 1))
            self.frame_clicked.emit(frame)
            event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.frames:
            self._dragging = True
            self.scrub_started.emit()
            self._select(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.buttons() & Qt.MouseButton.LeftButton:
            self._select(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._select(event)
            self._dragging = False
            self.scrub_finished.emit()
