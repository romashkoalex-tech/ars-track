"""Interactive Qt viewer for COLMAP landmarks, Gaussian scenes and surface meshes."""

from __future__ import annotations

import json
import math
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QProcess, QRectF, QSignalBlocker, QSize, Qt, QTemporaryDir, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QMenu, QSizePolicy,
    QSpinBox, QVBoxLayout, QWidget, QWidgetAction,
)
from shiboken6 import isValid

from . import splats
from .alignment_overlay import draw_ground, draw_guides
from .cube_overlay import CubeOverlay
from .i18n import Message, error_text, render_text, tr
from .interface import static_text_bindings
from .splat_refine import find_splat_renderer
from .theme import theme_colors
from .ui_icons import icon
from .viewport_controls import (
    DisplayMenu, ElidingLabel, NavigationMenu, PointDisplayMenu, ViewportTools, menu_button, point_display_style,
    tool_button,
)
from .viewport_scene import (
    ORTHO_AXES, POINT_SHAPES, OrbitView, OrthoView, ViewProjection, draw_points, gaussian_raster_camera,
    prepare_scene, shot_projection,
)

VIEW_NAMES = {"perspective": "Перспектива", "top": "Сверху", "front": "Спереди", "right": "Справа"}
DISPLAY_MODES = (("Точки трекинга", "points", "target"), ("Гауссовы сплаты", "splats", "splats"),
                 ("Меш", "mesh", "cube"))


class _Canvas(QWidget):
    cube_chosen = Signal(object)
    cube_moved = Signal(int, int, float, bool)
    dragged = Signal(float, float, bool)
    zoomed = Signal(float)
    reset_requested = Signal()
    resized = Signal()

    def __init__(self, parent: QWidget, name="perspective") -> None:
        super().__init__(parent)
        self.name = name
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(70, 60)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.image = QImage()
        self.message = ""
        self.previous = None
        self.pan = False
        self.cube_overlay = CubeOverlay()
        self.user_landmarks = np.empty((0, 3))
        self.pick_start = None
        self.pick_rect = QRectF()
        self.alignment = None
        self.projection = None
        self.show_title = self.grid = False
        self.center, self.radius = np.zeros(3), 1.
        self.navigation = ViewportTools(self)
        self.layout_button = None
        self._tools = ()

    def mount_navigation(self, display_menu, view_options):
        self._tools = (
            ("zoom-out", "Уменьшить 3D-вид", lambda: self.zoomed.emit(-1.)),
            ("zoom-in", "Увеличить 3D-вид", lambda: self.zoomed.emit(1.)),
            ("hand", "Перемещение 3D-вида", None),
            ("fit", "Вернуться к исходному ракурсу (Home)", self.reset_requested.emit),
        )
        self._nav_buttons = tuple(tool_button(self.navigation, glyph, caption) for glyph, caption, _ in self._tools)
        self.hand = self._nav_buttons[2]
        self.hand.setCheckable(True)
        self.hand.toggled.connect(self._sync_cursor)
        for (_, _, command), button in zip(self._tools, self._nav_buttons):
            if command is not None:
                button.clicked.connect(command)
        self.navigation_menu = NavigationMenu(self.navigation, self._nav_buttons, "Навигация 3D-вида")
        self.display_button = display_menu.button(self.navigation)
        self.view_options_button = menu_button(self.navigation, view_options)
        self.refresh_navigation()
        self._arrange_navigation()

    def mount_layout_menu(self, menu):
        self.layout_button = menu.button(self.navigation, glyph="split")
        self._arrange_navigation()

    def refresh_navigation(self):
        for (glyph, caption, _), button in zip(self._tools, self._nav_buttons):
            name = tr(caption)
            button.setIcon(icon(glyph, 16))
            button.setToolTip(name)
            button.setAccessibleName(name)
        self.navigation_menu.refresh_appearance()
        caption = tr("Вид и сетка")
        self.view_options_button.setIcon(icon("grid", 16))
        self.view_options_button.setToolTip(caption)
        self.view_options_button.setAccessibleName(caption)

    def _arrange_navigation(self):
        if not getattr(self, "_tools", ()):
            return
        menus = (self.display_button, self.view_options_button)
        if self.layout_button is not None:
            menus = (self.display_button, self.layout_button, self.view_options_button)
        self.navigation.arrange((*self._nav_buttons, *menus), compact_buttons=(self.navigation_menu.button, *menus))

    def _sync_cursor(self, *_args):
        if self.hand.isChecked():
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def sizeHint(self) -> QSize:
        return QSize(900, 530)

    def clear(self, message: str) -> None:
        self.image = QImage()
        self.projection = None
        self.message = render_text(message)
        self.update()

    def image_rect(self):
        frame_size = self.projection.frame_size if self.projection is not None else None
        if not frame_size:
            return QRectF(self.rect())
        width, height = frame_size
        fit = min(self.width() / width, self.height() / height)
        width, height = width * fit, height * fit
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def _project_pixels(self, points):
        target = self.image_rect()
        width, height = self.projection.size
        coords, visible = self.projection.project(points)
        coords = (coords + .5) * (target.width() / width, target.height() / height) + (target.x(), target.y())
        return coords, visible

    def project_to_widget(self, points):
        coords, visible = self._project_pixels(points)
        return [QPointF(x, y) for x, y in coords], visible

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        self.cube_overlay.reset_hits()
        self.pick_rect = QRectF()
        colors = theme_colors()
        painter.fillRect(self.rect(), QColor(colors["canvas"]))
        if not self.image.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            target = self.image_rect()
            painter.drawImage(target, self.image)
            if self.projection and (self.grid or self.alignment or self.cube_overlay.shapes or len(self.user_landmarks)):
                camera = self.projection
                size = camera.size
                painter.save()
                self.pick_rect = target
                if camera.lens is not None:
                    x, y, right, bottom = camera.lens.rect
                    sx, sy = target.width() / size[0], target.height() / size[1]
                    self.pick_rect = QRectF(target.x() + x * sx, target.y() + y * sy, (right - x) * sx, (bottom - y) * sy)
                painter.setClipRect(self.pick_rect)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                if self.grid:
                    draw_ground(painter, self.alignment, self.center, self.radius, self._project_pixels, camera.extrinsic[2],
                                camera.near, QColor(colors["canvas"]).lightness() > 128)
                if self.alignment:
                    draw_guides(painter, self.alignment, self.project_to_widget)
                if len(self.user_landmarks):
                    locations, visible = self.project_to_widget(self.user_landmarks)
                    for location, front in zip(locations, visible):
                        if front and self.pick_rect.contains(location):
                            painter.setPen(QPen(QColor("#181818"), 3.4))
                            painter.drawEllipse(location, 4.5, 4.5)
                            painter.setPen(QPen(QColor("#5ad7ff"), 1.6))
                            painter.drawEllipse(location, 4.5, 4.5)
                if self.cube_overlay.shapes:
                    self.cube_overlay.draw(painter, self.project_to_widget, camera.extrinsic[2])
                painter.restore()
        elif self.message:
            painter.setPen(QColor(colors["muted"]))
            painter.drawText(self.rect().adjusted(20, 10, -20, -10),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
        if self.show_title:
            metrics = painter.fontMetrics()
            caption = metrics.elidedText(tr(VIEW_NAMES[self.name]), Qt.TextElideMode.ElideRight, self.width() - 16)
            bounds = metrics.boundingRect(caption).adjusted(-5, -2, 5, 2)
            y = 5 if bounds.width() + 8 < self.navigation.x() else self.navigation.geometry().bottom() + 3
            bounds.moveTopLeft(self.rect().topLeft() + QPointF(6, y).toPoint())
            painter.fillRect(bounds, QColor(colors["window"]))
            painter.setPen(QColor(colors["text"]))
            painter.drawText(bounds, Qt.AlignmentFlag.AlignCenter, caption)

    def resizeEvent(self, event) -> None:
        self._arrange_navigation()
        self.resized.emit()
        super().resizeEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self.pan = (self.hand.isChecked() or event.button() != Qt.MouseButton.LeftButton or
                        bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
            self.pick_start = None
            if not self.pan and self.pick_rect.contains(event.position()) and self.cube_overlay.shapes:
                if self.cube_overlay.start_drag(event.position()):
                    self.cube_chosen.emit(self.cube_overlay.selected)
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
                    event.accept()
                    return
                self.pick_start = event.position()
            self.previous = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self.cube_overlay.drag:
            self.cube_moved.emit(*self.cube_overlay.movement(event.position()))
            event.accept()
            return
        if self.previous is not None:
            if self.pick_start is not None:
                if (event.position() - self.pick_start).manhattanLength() <= 4:
                    return
                self.pick_start = None
            delta = event.position() - self.previous
            self.previous = event.position()
            self.dragged.emit(delta.x(), delta.y(), self.pan)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self.cube_overlay.drag:
            self.cube_moved.emit(*self.cube_overlay.movement(event.position(), finish=True))
        elif self.pick_start is not None and (event.position() - self.pick_start).manhattanLength() <= 4:
            cube_id = self.cube_overlay.pick(event.position())
            if cube_id is not None or self.cube_overlay.selected is not None:
                self.cube_chosen.emit(cube_id)
        self.pick_start = None
        self.previous = None
        self._sync_cursor()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset_requested.emit()
            event.accept()

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120. or event.pixelDelta().y() / 70.
        if steps:
            self.zoomed.emit(steps)
            event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Home, Qt.Key.Key_F):
            self.reset_requested.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class SceneViewport(QWidget):
    _cpu_finished = Signal(int, str, object, object)
    shot_presented = Signal(int)
    point_style_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._solution = self._ply = self._mesh = self._scene = self._view = None
        self._mesh_to_tracking = None
        self._mesh_bounds = None
        self._generation = self._serial = 0
        self._preparing = self._drawing = self._closed = False
        self._dirty = {}
        self._ortho = {key: OrthoView(key) for key in ORTHO_AXES}
        self._alignment = self._shot_frame = self._shot_camera = None
        self._shot_deferred = False
        self._point_size, self._point_shape, self._points_visible = 5., "circle", True
        self._process = self._shared = None
        self._gpu_ready = self._gpu_busy = False
        self._gpu_backend, self._gpu_failure = None, ""
        self._gsplat_failed = False
        self._gpu_count = 0
        self._gpu_error = self._cpu_error = self._stderr = ""
        self._buffer = b""
        self._gpu_size = (0, 0)
        self._gpu_framed = False
        self._pending_splat = None
        self._next_shot = self._prepared_shot = None
        self._prefetch_epoch = 0
        self._timer = QTimer(self, singleShot=True, interval=10)
        self._timer.timeout.connect(self._render)
        self._release_timer = QTimer(self, singleShot=True, interval=1500)
        self._release_timer.timeout.connect(self._release_gpu)
        self._resize_timer = QTimer(self, singleShot=True, interval=300)
        self._resize_timer.timeout.connect(self._resize_gpu)
        self._cpu_finished.connect(self._cpu_done)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.mode_combo = QComboBox(self)
        for caption, mode, _ in DISPLAY_MODES:
            if mode != "mesh":
                self.mode_combo.addItem(caption, mode)
        self.mode_combo.setToolTip("Представление сцены")
        self.mode_combo.hide()
        self.display_menu = DisplayMenu(DISPLAY_MODES, self)
        self.display_menu.changed.connect(self.set_mode)
        self.display_menu.addSeparator()
        self.point_menu = PointDisplayMenu("Точки облака", "Показывать облако точек", self.display_menu)
        self.point_menu.changed.connect(self._change_cloud_points)
        self.display_menu.addMenu(self.point_menu)
        self.layout_menu = None
        self.view_options = QMenu(self)
        view_panel = QWidget(self.view_options)
        view_settings = QFormLayout(view_panel)
        view_settings.setContentsMargins(10, 4, 10, 6)
        self.radius_label = QLabel("Радиус")
        self.splat_size = QSpinBox()
        self.splat_size.setRange(25, 200)
        self.splat_size.setSingleStep(10)
        self.splat_size.setValue(100)
        self.splat_size.setSuffix(" %")
        self.splat_size.setKeyboardTracking(False)
        self.splat_size.setToolTip("Масштаб обученных гауссиан при просмотре")
        self.splat_size.setAccessibleName(self.splat_size.toolTip())
        view_settings.addRow(self.radius_label, self.splat_size)
        self.quad_button = QCheckBox("4 вида")
        self.quad_button.setToolTip("Перспектива, сверху, спереди и справа")
        self.grid_button = QCheckBox("Сетка")
        self.grid_button.setToolTip("Сетка плоскости XY")
        self.follow_button = QCheckBox("Камера шота")
        self.follow_button.setAccessibleName("Камера шота")
        self.follow_button.setToolTip("Смотреть из камеры текущего кадра")
        self._compact_controls = False
        for control in (self.quad_button, self.grid_button, self.follow_button):
            view_settings.addRow(control)
        controls = QWidgetAction(self.view_options)
        controls.setDefaultWidget(view_panel)
        self.view_options.addAction(controls)
        self.reset_button = self.view_options.addAction("Исходный вид")
        self.reset_button.setToolTip("Вернуться к исходному ракурсу (Home)")
        self.grid_layout = QGridLayout()
        self.grid_layout.setSpacing(2)
        layout.addLayout(self.grid_layout, 1)
        self.canvases = {}
        for i, name in enumerate(VIEW_NAMES):
            canvas = _Canvas(self, name)
            canvas.mount_navigation(self.display_menu, self.view_options)
            self.canvases[name] = canvas
            self.grid_layout.addWidget(canvas, i // 2, i % 2)
            canvas.reset_requested.connect(lambda key=name: self._reset_pane(key))
            canvas.resized.connect(lambda key=name: self._invalidate(view=key))
            canvas.dragged.connect(lambda dx, dy, pan, key=name: self._drag(key, dx, dy, pan))
            canvas.zoomed.connect(lambda steps, key=name: self._zoom(key, steps))
        self.canvas = self.canvases["perspective"]
        self.canvas.resized.connect(self._resize_timer.start)
        self.quad_button.toggled.connect(self._layout_changed)
        self.grid_button.toggled.connect(self.update_overlays)
        self.follow_button.toggled.connect(lambda _: self._invalidate(view="perspective"))
        self.follow_button.toggled.connect(lambda _: self._resize_timer.start())
        self._layout_changed(False)
        lower = QHBoxLayout()
        lower.setContentsMargins(8, 0, 8, 4)
        lower.setSpacing(8)
        self.count_label = ElidingLabel(objectName="muted")
        self.count_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lower.addWidget(self.count_label)
        lower.setStretch(0, 1)
        self.hint = QLabel("ЛКМ — орбита   ·   ПКМ — сдвиг   ·   колесо — наезд", objectName="muted")
        self.hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lower.addWidget(self.hint, 1)
        for canvas in self.canvases.values():
            canvas.setToolTip(self.hint.text())
        layout.addLayout(lower)

        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.splat_size.valueChanged.connect(self._invalidate)
        self.reset_button.triggered.connect(self.reset_view)
        self._static_text = static_text_bindings(self)
        self.refresh_language()

    def mount_layout_menu(self, menu):
        self.layout_menu = menu
        for canvas in self.canvases.values():
            canvas.mount_layout_menu(menu)

    def _layout_changed(self, quad):
        for name, canvas in self.canvases.items():
            canvas.setVisible(quad or name == "perspective")
            canvas.show_title = quad
        for index in (0, 1):
            stretch = int(index == 0 or quad)
            self.grid_layout.setRowStretch(index, stretch)
            self.grid_layout.setColumnStretch(index, stretch)
        self._invalidate()

    def set_alignment(self, alignment):
        if alignment is not self._alignment:
            self._alignment = alignment
            self.update_overlays()
            for key in ORTHO_AXES:
                self._invalidate(view=key)

    def update_overlays(self):
        for canvas in self.canvases.values():
            canvas.alignment, canvas.grid = self._alignment, self.grid_button.isChecked()
            canvas.update()

    def set_shot_frame(self, frame, camera, *, defer=False):
        if frame is self._shot_frame and camera is self._shot_camera and self._shot_deferred == defer:
            return
        self._shot_frame, self._shot_camera = frame, camera
        self._shot_deferred = defer
        if defer:
            return
        if self.follow_button.isChecked():
            prepared = self._prepared_shot
            if prepared and prepared[0] is frame and prepared[1] is camera:
                self._prepared_shot = None
                self._dirty.pop("perspective", None)
                self._display_projection("perspective", prepared[2], prepared[3], notify=False)
                return
            ahead = self._pending_splat[3] if self._pending_splat else None
            if ahead and ahead[0] is frame and ahead[1] is camera and ahead[2] == self._prefetch_epoch:
                # The running request will present as soon as its pixels arrive.
                self._dirty.pop("perspective", None)
                return
            if not frame or frame.get("world_from_camera") is None:
                self.canvas.clear(tr("Для этого кадра поза отсутствует"))
            self._invalidate(view="perspective", keep_prepared=True)
            if self._scene is not None and self.isVisible():
                self._render()

    def prepare_next_shot(self, frame, camera):
        if not (self._gpu_ready and self.isVisible() and self.follow_button.isChecked()):
            return
        pending = self._pending_splat[3] if self._pending_splat else None
        if any(item and item[0] is frame and item[1] is camera for item in (self._prepared_shot, pending, self._next_shot)):
            return
        self._next_shot = (frame, camera, self._prefetch_epoch)
        self._render()

    def displayed_shot_index(self):
        return self.canvas.projection.shot_index if self.canvas.projection is not None else None

    def waiting_for_shot(self):
        frame = self._shot_frame
        return bool(self.isVisible() and self.follow_button.isChecked() and self._solution and self._shot_camera
                    and frame and frame.get("world_from_camera") is not None and not self._cpu_error and not self._gpu_error
                    and self.displayed_shot_index() != frame.get("plate_index", frame["index"]))

    def set_scene(self, solution: dict | None, ply: Path | None, *, mesh: Path | None = None,
                  mesh_to_tracking=None) -> None:
        if self._closed:
            return
        ply = Path(ply).resolve() if ply is not None else None
        mesh = Path(mesh).resolve() if mesh is not None else None
        transform = None
        if mesh is not None and mesh_to_tracking is not None:
            matrix = np.asarray(mesh_to_tracking, dtype=np.float64)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError(Message("Некорректное преобразование координат меша."))
            transform = tuple(map(tuple, matrix.tolist()))
        if (solution is self._solution and ply == self._ply and mesh == self._mesh
                and transform == self._mesh_to_tracking):
            return
        self._release_gpu()
        self._generation += 1
        self._solution, self._ply, self._mesh = solution, ply, mesh
        self._mesh_to_tracking = transform
        self._mesh_bounds = None
        self._scene = self._view = None
        self._shot_frame = self._shot_camera = None
        self._shot_deferred = False
        for view in self._ortho.values():
            view.reset()
        self._preparing = self._drawing = False
        self._gpu_error = self._cpu_error = ""
        self._gsplat_failed = False
        self._gpu_count = 0
        default_mode = "mesh" if mesh is not None else "splats" if ply is not None else "points"
        with QSignalBlocker(self.mode_combo):
            mesh_index = self.mode_combo.findData("mesh")
            if mesh is not None and mesh_index < 0:
                self.mode_combo.addItem(tr("Меш"), "mesh")
            elif mesh is None and mesh_index >= 0:
                self.mode_combo.removeItem(mesh_index)
            self.mode_combo.setCurrentIndex(self.mode_combo.findData(default_mode))
        self._mode_changed()

    def refresh_theme(self) -> None:
        self.display_menu.refresh_appearance()
        for canvas in self.canvases.values():
            canvas.refresh_navigation()
        self.update_overlays()
        self._invalidate()

    def refresh_language(self) -> None:
        for setter, source in self._static_text:
            setter(tr(source))
        mesh_index = self.mode_combo.findData("mesh")
        if mesh_index >= 0:
            self.mode_combo.setItemText(mesh_index, tr("Меш"))
        self.set_compact_controls(self._compact_controls)
        self.view_options.setTitle(tr("Вид и сетка"))
        self.reset_button.setToolTip(tr("Вернуться к исходному ракурсу (Home)"))
        self.point_menu.refresh_language()
        self.display_menu.refresh_appearance()
        for canvas in self.canvases.values():
            canvas.refresh_navigation()
        self._sync_controls()
        self._placeholder(only_empty=True)
        self.update_overlays()

    def set_compact_controls(self, compact):
        self._compact_controls = compact
        self.follow_button.setText(tr("Камера шота"))
        self._fit_controls()

    def _fit_controls(self):
        self.hint.setVisible(self.width() >= 560)

    def set_mode(self, mode: str) -> None:
        available = self._available_modes()
        if mode not in available:
            raise ValueError(Message("Неизвестный режим 3D-вида: {0}", mode))
        if available[mode]:
            self.mode_combo.setCurrentIndex(self.mode_combo.findData(mode))

    def _available_modes(self):
        return {"points": self._solution is not None, "splats": self._ply is not None, "mesh": self._mesh is not None}

    def set_point_style(self, size_px: float, shape: str) -> None:
        if shape not in POINT_SHAPES or not math.isfinite(size_px):
            raise ValueError(Message("Некорректный размер или форма точек."))
        size_px = max(1., min(24., float(size_px)))
        if (size_px, shape) != (self._point_size, self._point_shape):
            self._point_size, self._point_shape = size_px, shape
            self.point_menu.set_style(self.cloud_point_style())
            if self.mode_combo.currentData() == "points":
                self._invalidate()

    def cloud_point_style(self):
        return {"size_px": round(self._point_size), "shape": self._point_shape, "visible": self._points_visible}

    def set_cloud_point_style(self, value):
        style = point_display_style(value)
        changed_visibility = style["visible"] != self._points_visible
        self._points_visible = style["visible"]
        self.set_point_style(style["size_px"], style["shape"])
        self.point_menu.set_style(style)
        if changed_visibility and self.mode_combo.currentData() == "points":
            self._invalidate()

    def _change_cloud_points(self, value):
        self.set_cloud_point_style(value)
        self.point_style_changed.emit(self.cloud_point_style())

    def reset_view(self) -> None:
        for view in self._ortho.values():
            view.reset()
        if self._scene is not None:
            self._reset_orbit()
        if self._gpu_error or self._cpu_error:
            if self._gpu_error:
                self._release_gpu()
            self._gpu_error = self._cpu_error = ""
            self._placeholder()
        self._invalidate()

    def _reset_orbit(self):
        self._view = OrbitView(self._scene)
        if self.mode_combo.currentData() == "mesh" and self._mesh_bounds is not None:
            self._view.fit_bounds(*self._mesh_bounds)

    def _reset_pane(self, name):
        if name == "perspective":
            if self._scene:
                self._reset_orbit()
            self.follow_button.setChecked(False)
        else:
            self._ortho[name].reset()
        self._invalidate(view=name)

    def _sync_controls(self) -> None:
        mode = self.mode_combo.currentData()
        gaussian = mode == "splats"
        available = self._available_modes()
        self.display_menu.set_mode(mode)
        for key, enabled in available.items():
            index = self.mode_combo.findData(key)
            if index >= 0:
                self.mode_combo.model().item(index).setEnabled(enabled)
            self.display_menu.set_available(key, enabled)
        self.display_menu.set_visible("mesh", available["mesh"])
        self.follow_button.setEnabled(bool(self._solution))
        self.mode_combo.setEnabled(any(available.values()))
        self.reset_button.setEnabled(any(available.values()))
        self.splat_size.setVisible(gaussian)
        self.radius_label.setVisible(gaussian)
        self._fit_controls()
        if gaussian:
            caption = tr("{0:,} гауссиан", self._gpu_count) if self._gpu_count else ""
        elif mode == "mesh":
            caption = tr("{0:,} треугольников", self._gpu_count) if self._gpu_count else ""
        elif self._scene is not None:
            count = len(self._scene.xyz)
            caption = (tr("{0:,} точек", count) if count == self._scene.total
                       else tr("{0:,} из {1:,} точек", count, self._scene.total))
        else:
            caption = ""
        self.count_label.setText(caption)
        self.count_label.setToolTip(caption)

    def _placeholder(self, only_empty=False) -> None:
        if not any(self._available_modes().values()):
            message = tr("3D-сцена появится после расчёта камеры.")
        elif self.mode_combo.currentData() != "points":
            message = self._gpu_error or self._cpu_error or tr("Загрузка геометрии…")
        else:
            message = self._cpu_error or tr("Подготовка точек трекинга…")
        for canvas in self.canvases.values():
            if not only_empty or canvas.image.isNull():
                canvas.clear(message)
        if self._gpu_error or self._cpu_error:
            self.shot_presented.emit(-1)

    def _mode_changed(self, *_args) -> None:
        self._release_gpu()
        self._gpu_count, self._gpu_error = 0, ""
        self._sync_controls()
        self._placeholder()
        if self.mode_combo.currentData() == "points":
            self._release_timer.start()
        else:
            self._release_timer.stop()
        self._invalidate()

    def _invalidate(self, *_args, view=None, keep_prepared=False) -> None:
        self._serial += 1
        if not keep_prepared and view in (None, "perspective"):
            self._prefetch_epoch += 1
            self._next_shot = self._prepared_shot = None
        for key in ((view,) if view else self.canvases):
            if key == "perspective" or self.quad_button.isChecked():
                self._dirty.setdefault(key, None)
            else:
                self._dirty.pop(key, None)
        if self.isVisible() and not self._closed and not self._timer.isActive():
            self._timer.start()

    def _canvas_size(self, name="perspective") -> tuple[int, int]:
        canvas = self.canvases[name]
        return max(1, canvas.width()), max(1, canvas.height())

    def _drag(self, name: str, dx: float, dy: float, pan: bool) -> None:
        if self._view is not None:
            if name == "perspective":
                self.follow_button.setChecked(False)
                self._view.drag(dx, dy, pan, self._canvas_size(name))
            else:
                self._ortho[name].drag(dx, dy, self._canvas_size(name), self._scene.radius)
            self._invalidate(view=name)

    def _zoom(self, name: str, steps: float) -> None:
        if self._view is not None:
            if name == "perspective":
                self.follow_button.setChecked(False)
                self._view.zoom(steps)
            else:
                self._ortho[name].zoom(steps)
            self._invalidate(view=name)

    def _submit(self, kind: str, work) -> None:
        generation = self._generation
        finished = self._cpu_finished

        def run():
            try:
                value, error = work(), ""
            except Exception as exc:
                value, error = None, error_text(exc)
            try:
                finished.emit(generation, kind, value, error)
            except RuntimeError:
                pass  # The widget was destroyed while a CPU job was finishing.

        QThreadPool.globalInstance().start(run)

    def _cpu_done(self, generation: int, kind: str, value, error: str) -> None:
        if generation != self._generation or self._closed:
            return
        if kind == "prepare":
            self._preparing = False
            if not error:
                self._scene, self._view = value, OrbitView(value)
                self._sync_controls()
        else:
            self._drawing = False
            if not error and self.mode_combo.currentData() == "points":
                name, projection, pixels = value
                self._present(name, projection, pixels)
        if error:
            self._cpu_error = Message("Ошибка 3D-вида. {0}", error)
            self._placeholder()
            return
        self._render()

    def _present(self, name, projection, pixels, warp=None):
        if name == "perspective":
            frame = self._shot_frame
            following = self.follow_button.isChecked() and self._solution is not None
            if following and (self._shot_deferred or not frame or frame.get("world_from_camera") is None
                              or projection.shot_index != frame.get("plate_index", frame["index"])):
                return
            if not following and projection.shot_index is not None:
                return
        self._display_projection(name, projection, self._frame_image(projection, pixels, warp))

    def _frame_image(self, projection, pixels, warp):
        background = QColor(theme_colors()["canvas"]).red()
        if projection.lens is not None:
            pixels = projection.lens.apply(pixels, background, warp)
        elif warp is not None:
            pixels = cv2.warpAffine(pixels, warp, projection.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderValue=(background,) * 3)
        h, w, _ = pixels.shape
        return QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888).copy()

    def _display_projection(self, name, projection, image, *, notify=True):
        canvas = self.canvases[name]
        canvas.image = image
        canvas.projection = projection
        if name in self._ortho:
            view = self._ortho[name]
            center = self._scene.bounds_center
            canvas.center = center + view.pan @ projection.extrinsic[:2, :3]
            canvas.radius = self._scene.radius / view.zoom_factor
        else:
            canvas.center = self._view.pivot
            canvas.radius = self._scene.radius
        canvas.update()
        if notify and projection.shot_index is not None:
            self.shot_presented.emit(projection.shot_index)

    def _projection(self, name, canvas, size):
        if name in self._ortho:
            basis = self._alignment.basis if self._alignment else np.eye(3)
            return self._ortho[name].projection(self._scene, basis, canvas, size)
        if self.follow_button.isChecked() and self._solution:
            if not self._shot_frame or self._shot_frame.get("world_from_camera") is None or not self._shot_camera:
                return None
            return shot_projection(self._shot_frame, self._shot_camera, canvas, size, self._scene,
                                   frame_only=self._framed_gpu())
        return ViewProjection(*self._view.camera(canvas, size), size)

    def _render(self) -> None:
        if self._closed or not self.isVisible() or not any(self._available_modes().values()):
            return
        points = self.mode_combo.currentData() == "points"
        if self._cpu_error or (not points and self._gpu_error):
            return
        if self._scene is None:
            if not self._preparing:
                self._preparing = True
                solution, ply = self._solution or {}, self._ply
                self._submit("prepare", lambda: prepare_scene(solution, ply))
            return
        if not points and self._process is None:
            self._start_gpu()
            return
        if (points and self._drawing) or (not points and (not self._gpu_ready or self._gpu_busy)):
            return
        while self._dirty or self._next_shot is not None:
            ahead = None
            if self._dirty:
                name = next(iter(self._dirty))
                del self._dirty[name]
            else:
                name = "perspective"
                ahead, self._next_shot = self._next_shot, None
                if points or not self.follow_button.isChecked():
                    continue
            if name != "perspective" and not self.quad_button.isChecked():
                continue
            if not ahead and name == "perspective" and self._shot_deferred and self.follow_button.isChecked():
                continue
            canvas = self._canvas_size(name)
            ratio = min(1., 1400 / max(canvas))
            size = tuple(max(1, round(side * ratio)) for side in canvas) if points else self._gpu_size
            if ahead:
                projection = shot_projection(ahead[0], ahead[1], canvas, size, self._scene, frame_only=self._framed_gpu())
            else:
                projection = self._projection(name, canvas, size)
            if projection is None:
                self.canvases[name].clear(tr("Для этого кадра поза отсутствует"))
                continue
            background = QColor(theme_colors()["canvas"]).red()
            if points:
                self._drawing = True
                scene = self._scene
                diameter, shape = max(1, round(self._point_size * ratio)), self._point_shape
                visible = self._points_visible
                def render_points():
                    if visible:
                        pixels = draw_points(scene, *size, projection.render_matrix, projection.extrinsic, projection.near,
                                             projection.far, diameter, shape, background, projection.orthographic)
                    else:
                        pixels = np.full((size[1], size[0], 3), background, dtype=np.uint8)
                    return name, projection, pixels
                self._submit("points", render_points)
            else:
                if self._gpu_backend != "open3d":
                    matrix = projection.render_matrix.copy()
                    # Standard triangles and gsplat sample at pixel centers in corner coordinates.
                    matrix[:2, 2] += .5
                    extrinsic, warp = projection.extrinsic, None
                else:
                    matrix, extrinsic, warp = gaussian_raster_camera(projection.render_matrix, projection.extrinsic, size)
                self._pending_splat = (name, projection, warp, ahead)
                request = dict(serial=self._serial, matrix=matrix.tolist(), extrinsic=extrinsic.tolist(),
                               near=projection.near, far=projection.far, orthographic=projection.orthographic,
                               scale=self.splat_size.value() / 100., background=background)
                self._gpu_busy = True
                self._process.write((json.dumps(request) + "\n").encode("ascii"))
            return

    def _framed_gpu(self):
        return (self.mode_combo.currentData() in ("splats", "mesh") and self._solution is not None
                and self.follow_button.isChecked() and not self.quad_button.isChecked())

    def _target_size(self):
        w, h = self._canvas_size()
        ratio = min(1536 / max(w, h), self.canvas.devicePixelRatioF())
        gaussian = self.mode_combo.currentData() == "splats"
        if self._scene.pose is not None:
            ref_w, ref_h = self._scene.image_size
            fit = min(w / ref_w, h / ref_h)
            # Sample at the training density. Giant projected footprints at display
            # resolution can disappear in the native offscreen renderer on HiDPI.
            if gaussian:
                ratio = min(ratio, self._scene.splat_resolution / (max(ref_w, ref_h) * fit))
            if self._framed_gpu():
                # Qt fills the letterbox. Only allocate GPU samples occupied by the shot.
                w, h = ref_w * fit, ref_h * fit
        elif gaussian:
            ratio = min(ratio, self._scene.splat_resolution / max(w, h))
        return tuple(max(64, round(side * ratio / 8) * 8) for side in (w, h))

    def _resize_gpu(self):
        if not self.isVisible() or self._process is None or self._scene is None or self._closed:
            return
        scale = np.asarray(self._target_size()) / self._gpu_size
        framing_changed = self._gpu_framed != self._framed_gpu()
        if scale.max() > 1.6 or scale.min() < .55 or (framing_changed and np.abs(scale - 1).max() > .2):
            self._release_gpu()
            self._invalidate()

    def _start_gpu(self) -> None:
        mesh = self.mode_combo.currentData() == "mesh"
        python = None if mesh or self._gsplat_failed else splats.find_gsplat_python()
        backend = "mesh" if mesh else "gsplat" if python is not None else "open3d"
        if python is None:
            python = find_splat_renderer()
        if python is None:
            self._gpu_error = (Message("Для просмотра меша нужен Open3D. Запустите Setup.ps1.") if mesh else
                               Message("Для просмотра Gaussian Splats запустите Setup.ps1 с компонентом gsplat или Open3D."))
            self._placeholder()
            return
        self._gpu_size = width, height = self._target_size()
        self._gpu_framed = self._framed_gpu()
        try:
            self._shared = SharedMemory(create=True, size=width * height * 3)
        except OSError as exc:
            self._gpu_error = Message("Не удалось выделить память для 3D-вида. {0}", exc)
            self._placeholder()
            return
        self._buffer, self._stderr = b"", ""
        self._gpu_backend, self._gpu_failure = backend, ""
        p = self._process = QProcess(self)
        p.readyReadStandardOutput.connect(lambda: self._gpu_stdout(p))
        p.readyReadStandardError.connect(lambda: self._gpu_stderr(p))
        p.finished.connect(lambda *_args: self._gpu_finished(p))
        p.errorOccurred.connect(lambda error: self._gpu_process_error(p, error))
        asset = self._mesh if mesh else self._ply
        arguments = ["-I", "-u", "-X", "utf8"]
        scene = [str(asset), self._shared.name, str(width), str(height)]
        if backend == "gsplat":
            arguments.extend((str(Path(__file__).with_name("gsplat_render.py")), "viewport", *scene))
            p.start(str(python), arguments)
            return
        arguments.extend((str(Path(__file__).with_name("viewport_worker.py")), *scene))
        if not asset.name.isascii():
            stage = QTemporaryDir()
            if not stage.isValid():
                self._gpu_error = Message("Не удалось создать временную папку для чтения PLY.")
                self._gpu_finished(p)
                return
            arguments.append(stage.path())
            # The UI owns the staging directory even if a load is cancelled mid-copy.
            p.finished.connect(lambda *_args: stage.remove())
        else:
            arguments.append("")
        if mesh:
            arguments.extend(("mesh", json.dumps(self._mesh_to_tracking)))
        p.start(str(python), arguments)

    def _gpu_stdout(self, process: QProcess) -> None:
        if process is not self._process or not isValid(process):
            return
        self._buffer += bytes(process.readAllStandardOutput())
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            _, marker, payload = line.partition(b"SPLATS_VIEW ")
            if not marker:
                continue
            try:
                event = json.loads(payload)
            except (ValueError, UnicodeDecodeError):
                continue
            if event.get("event") == "ready":
                self._gpu_count, self._gpu_ready = event["count"], True
                mesh = self._gpu_backend == "mesh"
                if (mesh and self._mesh_bounds is None) or (not mesh and self._scene.pose is None and not len(self._scene.xyz)):
                    low, high = np.asarray(event["bounds"])
                    self._scene.pivot = (low + high) / 2.
                    self._scene.bounds_center = self._scene.pivot.copy()
                    self._scene.radius = max(.0001, float(np.linalg.norm(high - low) / 2.))
                    self._scene.distance = 2.8 * self._scene.radius
                    if mesh:
                        self._mesh_bounds = low, high
                    self._reset_orbit()
                self._sync_controls()
            elif event.get("event") == "frame":
                self._gpu_busy = False
                if self._pending_splat and self.mode_combo.currentData() != "points":
                    name, projection, warp, ahead = self._pending_splat
                    self._pending_splat = None
                    width, height = self._gpu_size
                    native = np.ndarray((height, width, 3), dtype=np.uint8, buffer=self._shared.buf)
                    if ahead and ahead[2] != self._prefetch_epoch:
                        continue
                    if ahead and (ahead[0] is not self._shot_frame or ahead[1] is not self._shot_camera or self._shot_deferred):
                        image = self._frame_image(projection, native, warp)
                        self._prepared_shot = (ahead[0], ahead[1], projection, image)
                    else:
                        self._present(name, projection, native, warp)
            elif event.get("event") == "error":
                self._gpu_ready = False
                failure = Message("Ошибка 3D-вида. {0}", Message(event["message"]))
                if self._gpu_backend == "gsplat":
                    self._gpu_failure = failure
                else:
                    self._gpu_error = failure
                    if self.mode_combo.currentData() != "points":
                        self._placeholder()
        self._render()

    def _gpu_stderr(self, process: QProcess) -> None:
        if process is self._process and isValid(process):
            data = bytes(process.readAllStandardError())
            self._stderr = (self._stderr + data.decode("utf-8", errors="replace"))[-1500:]

    def _gpu_process_error(self, process: QProcess, error) -> None:
        if process is self._process and error == QProcess.ProcessError.FailedToStart:
            self._gpu_failure = Message("Не удалось запустить рендерер. {0}", process.errorString())
            self._gpu_finished(process)

    def _gpu_finished(self, process: QProcess) -> None:
        if not isValid(process) or not isValid(self):
            return
        if process is self._process:
            fallback = self._gpu_backend == "gsplat" and find_splat_renderer() is not None
            failure = self._gpu_error or self._gpu_failure or Message(
                "Рендерер завершил работу (код {0}). {1}", process.exitCode(), self._stderr.strip())
            self._release_gpu()
            if fallback:
                self._gsplat_failed = True
                self._invalidate()
            else:
                self._gpu_error = failure
                if self.mode_combo.currentData() != "points":
                    self._placeholder()
        process.deleteLater()

    def _release_gpu(self) -> None:
        process, self._process = self._process, None
        self._gpu_ready = self._gpu_busy = False
        self._gpu_backend, self._gpu_failure = None, ""
        self._pending_splat = None
        self._next_shot = self._prepared_shot = None
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            process.kill()
            if self._closed:
                process.waitForFinished(1500)
        if self._shared is not None:
            self._shared.close()
            self._shared.unlink()
            self._shared = None

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._release_timer.stop()
        self._invalidate()

    def resizeEvent(self, event) -> None:
        self._fit_controls()
        super().resizeEvent(event)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        if not self._closed:
            self._release_timer.start()

    def shutdown(self) -> None:
        self._closed = True
        self._timer.stop()
        self._release_timer.stop()
        self._resize_timer.stop()
        self._release_gpu()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
