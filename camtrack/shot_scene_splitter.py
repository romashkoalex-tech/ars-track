"""Shared two-pane layout for comparing a shot with its 3D scene."""

from PySide6.QtCore import QEvent, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSplitter, QSplitterHandle, QVBoxLayout, QWidget

from .i18n import tr
from .theme import theme_colors


_MIN_COMPARISON_CANVAS = 72


class _ComparisonHandle(QSplitterHandle):
    def __init__(self, splitter):
        super().__init__(splitter.orientation(), splitter)
        self.refresh_language()

    def refresh_language(self):
        self.setAccessibleName(tr("Разделитель шота и 3D"))
        self.setToolTip(tr("Перетащите для изменения ширины шота и 3D-вида"))

    def event(self, event):
        if event.type() in (QEvent.Type.Enter, QEvent.Type.Leave):
            self.update()
        return super().event(event)

    def paintEvent(self, _event):
        colors = theme_colors()
        painter = QPainter(self)
        x = self.width() // 2
        painter.fillRect(self.rect(), QColor(colors["surface"]))
        painter.setPen(QPen(QColor(colors["border"])))
        painter.drawLine(x, 3, x, max(3, self.height() - 4))
        grip_height = min(34, self.height() - 12)
        if grip_height > 0:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors["primary"] if self.underMouse() else colors["strong_border"]))
            grip = QRectF(x - 2.5, (self.height() - grip_height) * .5, 5, grip_height)
            painter.drawRoundedRect(grip, 2.5, 2.5)


class ShotSceneSplitter(QSplitter):
    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal, objectName="shotSceneSplitter")
        self._comparison = False
        self._scene = None
        self._default_canvas_height = None
        self._default_plate_height = None
        self._preferred_sizes = [1000, 1000]
        self.setChildrenCollapsible(False)
        self.setHandleWidth(14)
        self.shot_pane = QWidget()
        self._shot_layout = QVBoxLayout(self.shot_pane)
        self._shot_layout.setContentsMargins(0, 0, 0, 0)
        self.addWidget(self.shot_pane)
        self.splitterMoved.connect(self._remember_sizes)
        self._alignment_timer = QTimer(self, singleShot=True)
        self._alignment_timer.timeout.connect(self._align_shot)

    def createHandle(self):
        return _ComparisonHandle(self)

    def refresh_language(self):
        handle = self.handle(1)
        if handle is not None:
            handle.refresh_language()

    def mount_shot(self, plate):
        self._shot_layout.addWidget(plate)
        plate.show()

    def bind_scene(self, scene):
        self._scene = scene
        self._default_canvas_height = scene.canvas.minimumHeight()
        scene.installEventFilter(self)
        scene.canvas.installEventFilter(self)
        scene.quad_button.toggled.connect(lambda _checked: self._alignment_timer.start())

    def eventFilter(self, widget, event):
        if self._comparison and self._scene is not None and widget in (self._scene, self._scene.canvas):
            if event.type() in (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show):
                # The viewport and its canvas can change geometry independently.
                self._alignment_timer.start()
        return super().eventFilter(widget, event)

    def set_comparison(self, enabled, plate):
        if self._default_plate_height is None:
            self._default_plate_height = plate.minimumHeight()
        self._comparison = enabled
        plate.setMinimumHeight(_MIN_COMPARISON_CANVAS if enabled else self._default_plate_height)
        if enabled:
            self.setContentsMargins(8, 6, 8, 6)
            self.setStretchFactor(0, 1)
            self.setStretchFactor(1, 1)
            self.setSizes(self._preferred_sizes)
        else:
            self.setContentsMargins(0, 0, 0, 0)
        self._align_shot()
        self._alignment_timer.start()

    def _remember_sizes(self):
        sizes = self.sizes()
        if self._comparison and len(sizes) == 2 and all(sizes):
            self._preferred_sizes = sizes

    def _align_shot(self, *_):
        top = bottom = 0
        if self._scene is not None:
            shared_canvas = self._comparison and not self._scene.quad_button.isChecked()
            view = self._scene.canvas
            view.setMinimumHeight(_MIN_COMPARISON_CANVAS if shared_canvas else self._default_canvas_height)
            if shared_canvas:
                canvas = view.geometry()
                if 0 <= canvas.top() <= canvas.bottom() < self._scene.height():
                    top, bottom = canvas.top(), self._scene.height() - canvas.bottom() - 1
        self._shot_layout.setContentsMargins(0, top, 0, bottom)
        self._shot_layout.activate()
