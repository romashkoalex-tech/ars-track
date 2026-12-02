"""The Nodes workspace, with an inspector and a coalescing frame preview."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from math import isfinite

import numpy as np
from PySide6.QtCore import QRectF, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QBoxLayout,
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QMenu, QPushButton, QSizePolicy, QSplitter, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from .i18n import Message, error_text, render_text, tr
from .node_canvas import GraphNavigation, NodeCanvas
from .node_graph import Graph, REFINE_LIMIT, SPECS, Z_LIMIT, load_graph, save_graph
from .node_library import NodeLibrary, populate_node_menu
from .node_render import DepthStatus, NodeRenderer
from .theme import theme_colors
from .ui_icons import icon
from .viewer import PlateView
from .viewport_controls import ElidingLabel


DEPTH_UNITS = {"meters": "м (оценка)", "tracking_units": "единицы трекинга", "relative": "относительная глубина"}
PREVIEW_MODES = (("Шот", "image", "shot"), ("Матте", "matte", "matte"),
                 ("Альфа", "alpha", None), ("Z", "depth", "stack"))
Z_PRECISION = 6
Z_STEP = 10 ** -Z_PRECISION


def _node(graph, ident):
    if ident is not None:
        try:
            return graph.node(ident)
        except KeyError:
            pass
    return None


def _depth_output(graph, ident, output=None):
    pending = [(ident, output)]
    visited = set()
    while pending:
        current, key = pending.pop()
        node = _node(graph, current)
        if node is None or (current, key) in visited:
            continue
        visited.add((current, key))
        for port in SPECS[node.kind].outputs:
            if port.type == "depth" and (key is None or key == port.key):
                return current, port.key
        for port in reversed(SPECS[node.kind].inputs):
            link = graph.source(current, port.key)
            if link is not None:
                pending.append((link.source, link.output))
    return None


def _depth_source(graph, ident):
    branch = _depth_output(graph, ident)
    return branch[0] if branch else None


def _output_type(graph, node, output=None):
    spec = SPECS[node.kind]
    if spec.outputs:
        if output is not None:
            return next((port.type for port in spec.outputs if port.key == output), None)
        return spec.outputs[0].type
    if not spec.inputs:
        return None
    port = spec.inputs[0]
    if port.type != "any":
        return port.type
    link = graph.source(node.id, port.key)
    if link is not None:
        upstream = SPECS[graph.node(link.source).kind]
        return next(output.type for output in upstream.outputs if output.key == link.output)
    return None


def _image(pixels):
    array = np.ascontiguousarray(pixels, dtype=np.uint8)
    height, width = array.shape[:2]
    fmt = QImage.Format.Format_Grayscale8 if array.ndim == 2 else QImage.Format.Format_RGB888
    return QImage(array.data, width, height, array.strides[0], fmt).copy()


@dataclass(frozen=True)
class PreviewRequest:
    renderer: NodeRenderer
    graph: Graph
    index: int
    target: str | None
    range_node: str | None
    depth_node: str | None
    mode: str
    max_side: int
    inspect_node: str | None = None
    scene_nodes: tuple = ()
    target_output: str | None = None
    depth_output: str | None = None
    plate_display: str | None = None
    matte_nodes: tuple = ()


@dataclass
class PreviewResult:
    image: QImage
    depth_thumb: QImage
    depth_status: DepthStatus | None = None
    note: str = ""
    alpha: np.ndarray | None = None


def _render_preview(request):
    renderer, graph, index = request.renderer, request.graph, request.index
    frame = renderer.frame(graph, index, max_side=request.max_side)
    result = PreviewResult(QImage(), QImage())
    try:
        if request.depth_node or request.range_node:
            result.depth_status = renderer.depth_status()
        if request.mode == "depth":
            if request.depth_node is None:
                raise ValueError(Message("Добавьте и подключите ноду «Карта глубины»."))
            result.image = _image(frame.render(request.depth_node).display())
        elif request.mode == "image":
            target = _node(graph, request.target)
            value = (frame.render(target.id) if target and _output_type(graph, target) == "image"
                     else frame.plate())
            result.image = _image(value.pixels)
        else:
            if request.target is None:
                raise ValueError(Message("Закрепите в превью выход матте."))
            value = frame.render(request.target)
            if value.kind != "matte":
                raise ValueError(Message("Закрепите в превью выход матте."))
            if request.mode == "alpha":
                result.image = _image(np.rint(value.pixels * 255))
            else:
                result.image = _image(frame.plate().pixels)
                result.alpha = np.rint(value.pixels * 65535).astype(np.uint16)
    except Exception as exc:
        result.note = error_text(exc)
        try:
            result.image = _image(frame.plate().pixels)
        except Exception:
            pass
    if request.range_node and graph.source(request.range_node, "z") is not None:
        try:
            result.depth_thumb = _image(frame.input(request.range_node, "z").display())
        except Exception:
            pass
    return result


class ZRangeRamp(QWidget):
    """A display ramp with two draggable thresholds. Numeric fields remain editable."""

    committed = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(29)
        self.setMinimumWidth(100)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self._limits = (0., 1.)
        self._values = (0., 1.)
        self._handle = None

    def set_values(self, limits, values):
        self._limits, self._values = limits, values
        self.update()

    def _track(self):
        return QRectF(6, 7, max(1, self.width() - 12), 15)

    def _position(self, value):
        low, high = self._limits
        track = self._track()
        value = min(high, max(low, value))
        # Use the same inverse-depth scale as the Z preview for useful precision near the camera.
        fraction = (1. - low / value) / (1. - low / high) if low > 0. else (value - low) / (high - low)
        return track.left() + track.width() * fraction

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = theme_colors()
        track = self._track()
        gradient = QLinearGradient(track.topLeft(), track.topRight())
        gradient.setColorAt(0, QColor("#e9edf2"))
        gradient.setColorAt(1, QColor("#12161c"))
        painter.setPen(QPen(QColor(colors["strong_border"])))
        painter.setBrush(gradient)
        painter.drawRoundedRect(track, 2., 2.)
        painter.setPen(QPen(QColor(colors["strong"]), 1))
        painter.setBrush(QColor(colors["primary"] if self.isEnabled() else colors["disabled"]))
        for value in self._values:
            painter.drawRoundedRect(QRectF(self._position(value) - 4, 3, 8, 23), 2., 2.)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            x = event.position().x()
            self._handle = min(range(2), key=lambda index: abs(x - self._position(self._values[index])))
            self._move(x)
            event.accept()

    def mouseMoveEvent(self, event):
        if self._handle is not None:
            self._move(event.position().x())

    def mouseReleaseEvent(self, event):
        if self._handle is not None and event.button() == Qt.MouseButton.LeftButton:
            self._move(event.position().x())
            self._handle = None
            self.committed.emit(*self._values)
            event.accept()

    def _move(self, x):
        low, high = self._limits
        track = self._track()
        fraction = min(1., max(0., (x - track.left()) / track.width()))
        value = low / (1. - fraction * (1. - low / high)) if low > 0. else low + (high - low) * fraction
        value = round(min(high, max(low, value)), Z_PRECISION)
        near, far = self._values
        self._values = ((min(value, far - Z_STEP), far) if self._handle == 0 else
                        (near, max(value, near + Z_STEP)))
        self.update()


def _label(text="", style="muted"):
    return QLabel(text, objectName=style, wordWrap=True, textFormat=Qt.TextFormat.PlainText)


class ZField(QDoubleSpinBox):
    def textFromValue(self, value):
        text = super().textFromValue(value)
        separator = self.locale().decimalPoint()
        return text.rstrip("0").removesuffix(separator) if separator in text else text


def _spin(low, high, decimals, step, suffix="", *, cls=QDoubleSpinBox):
    control = cls(decimals=decimals, singleStep=step, keyboardTracking=False, suffix=suffix)
    control.setRange(low, high)
    control.setMinimumWidth(96)
    return control


class DepthThumbnail(QLabel):
    def __init__(self):
        super().__init__(alignment=Qt.AlignmentFlag.AlignCenter)
        self._image = QImage()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(132)
        self.setToolTip("Вход Z")

    def set_image(self, image):
        self._image = image
        self._scale_image()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._scale_image()

    def _scale_image(self):
        if self._image.isNull():
            self.clear()
        else:
            self.setPixmap(QPixmap.fromImage(self._image).scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            ))


class NodeEditor(QWidget):
    graph_changed = Signal(object, object)
    error = Signal(object)
    frame_presented = Signal(int)
    depth_requested = Signal()
    matte_requested = Signal(object)
    export_requested = Signal(str)
    _preview_ready = Signal()
    preview_modes = PREVIEW_MODES
    default_mode = "matte"
    grouped_catalog = False

    def __init__(self):
        super().__init__()
        self.project = None
        self.graph = Graph()
        self.active = False
        self._closed = False
        self._load_error = self._renderer = self._context = self._depth_status = None
        self._objects = ()
        self._idle = True
        self._has_runtime = False
        self._graph_available = False
        self._index = 0
        self._playing = False
        self._scrubbing = False
        self._direction = 0
        self._loop = False
        self._playback_bounds = None
        self._need_fit = True
        self._pinned = None
        self._pinned_output = None
        self._mode = self.default_mode
        self._desired = self._submitted = self._future = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="node-preview")
        self._preview_ready.connect(self._finish_preview, Qt.ConnectionType.QueuedConnection)
        self._source_thumbnail = QImage()
        self._build_workspace()
        self._build_inspector()

    def _build_workspace(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(8)
        layout.addWidget(self.splitter)

        viewer = QFrame(objectName="plateCard")
        self.viewer_layout = view = QVBoxLayout(viewer)
        view.setContentsMargins(8, 4, 8, 6)
        view.setSpacing(4)
        bar = QHBoxLayout()
        bar.setContentsMargins(2, 2, 2, 2)
        bar.setSpacing(6)
        bar.addWidget(_label("Превью", "section"))
        self._build_preview_controls(bar)
        self._set_mode(self.default_mode, request=False)
        self.preview_label = ElidingLabel(objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        bar.addWidget(self.preview_label, 1)
        view.addLayout(bar)
        self.plate = PlateView()
        self.plate.show_tracks = self.plate.show_mask = False
        self.plate.resized.connect(self._queue_preview)
        self.plate.zoom_changed.connect(self._queue_preview)
        self.preview_stack = QStackedWidget()
        self.preview_stack.addWidget(self.plate)
        view.addWidget(self.preview_stack, 1)
        self.preview_note = _label("", "warning")
        self._preview_message = ""
        self.preview_note.setContentsMargins(2, 2, 2, 2)
        self.preview_note.hide()
        view.addWidget(self.preview_note)
        self.splitter.addWidget(viewer)

        graph_card = QFrame(objectName="graphCard")
        graph_layout = QVBoxLayout(graph_card)
        graph_layout.setContentsMargins(1, 1, 1, 1)
        graph_layout.setSpacing(0)
        self.graph_toolbar = toolbar = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        toolbar.setContentsMargins(8, 5, 8, 5)
        toolbar.setSpacing(6)
        controls = QWidget()
        control_row = QHBoxLayout(controls)
        control_row.setContentsMargins(0, 0, 0, 0)
        control_row.setSpacing(6)
        self.add = QPushButton("Добавить ноду")
        control_row.addWidget(self.add)
        self.library_toggle = QToolButton(checkable=True, objectName="previewTool")
        self.library_toggle.setProperty("dynamicNodeCatalog", True)
        self.library_toggle.setIconSize(QSize(16, 16))
        self.library_toggle.toggled.connect(self._set_library_visible)
        control_row.addWidget(self.library_toggle)
        toolbar.addWidget(controls, alignment=Qt.AlignmentFlag.AlignLeft)
        toolbar.addStretch(1)
        self.canvas = NodeCanvas()
        self.canvas.grouped_catalog = self.grouped_catalog
        self._build_node_menu()
        self.canvas.setMinimumHeight(112)
        self.graph_navigation = GraphNavigation(self.canvas)
        toolbar.addWidget(self.graph_navigation)
        graph_layout.addLayout(toolbar)
        self.canvas.graph_edited.connect(self.commit_graph)
        self.canvas.node_selected.connect(self._selected_changed)
        self.canvas.node_preview_requested.connect(self._preview_node)
        self.canvas.error.connect(self.error)
        self.node_library = NodeLibrary()
        self.node_library.add_requested.connect(self.canvas.add_node)
        self.library_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.library_splitter.setChildrenCollapsible(False)
        self.library_splitter.addWidget(self.node_library)
        self.library_splitter.addWidget(self.canvas)
        self.library_splitter.setStretchFactor(0, 0)
        self.library_splitter.setStretchFactor(1, 1)
        self.library_splitter.setSizes([220, 760])
        self.node_library.hide()
        self._update_library_toggle()
        graph_layout.addWidget(self.library_splitter, 1)
        self.splitter.addWidget(graph_card)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([480, 310])
        self._graph_layout_sizes = {False: [480, 310], True: [640, 385]}

    def set_vertical_graph(self, enabled):
        if self.canvas.vertical == enabled:
            return
        self._graph_layout_sizes[self.canvas.vertical] = self.splitter.sizes()
        self.splitter.setOrientation(Qt.Orientation.Horizontal if enabled else Qt.Orientation.Vertical)
        self.graph_toolbar.setDirection(QBoxLayout.Direction.TopToBottom if enabled else QBoxLayout.Direction.LeftToRight)
        self.graph_toolbar.setStretch(1, 0 if enabled else 1)
        self.graph_toolbar.setAlignment(self.graph_navigation, Qt.AlignmentFlag.AlignLeft if enabled else Qt.AlignmentFlag.AlignRight)
        self.library_splitter.setOrientation(Qt.Orientation.Vertical if enabled else Qt.Orientation.Horizontal)
        self.library_splitter.setSizes([220, 760])
        self.splitter.setSizes(self._graph_layout_sizes[enabled])
        self.canvas.set_vertical(enabled)

    def _set_library_visible(self, visible):
        self.node_library.setVisible(visible)
        self._update_library_toggle()

    def _build_node_menu(self):
        previous = self.add.menu()
        menu = QMenu(self.add)
        self._node_menu_text = populate_node_menu(menu, self.canvas.add_node, grouped=self.grouped_catalog)
        self.add.setMenu(menu)
        if previous is not None:
            previous.deleteLater()

    def _update_library_toggle(self):
        self.library_toggle.setIcon(icon("nodes", 16))
        self.library_toggle.setAccessibleName(tr("Библиотека нод"))
        self.library_toggle.setToolTip(tr("Скрыть библиотеку нод" if self.library_toggle.isChecked()
                                       else "Показать библиотеку нод"))

    def refresh_library(self):
        self.node_library.refresh_appearance()
        for setter, source in self._node_menu_text:
            setter(tr(source))

    def reload_catalog(self, *, refresh=True):
        self._build_node_menu()
        self._reload_parameter_forms()
        if refresh:
            self.refresh_appearance()

    def _parameter_form(self, column, **controls):
        form = QFormLayout()
        column.addLayout(form)
        labels = {key: _label() for key, control in controls.items() if not isinstance(control, QCheckBox)}
        for widget in (*controls.values(), *labels.values()):
            widget.setProperty("dynamicNodeCatalog", True)
        return form, controls, labels

    def _reload_parameter_forms(self):
        self._parameter_captions = []

        def caption(setter, source):
            self._parameter_captions.append((setter, source))
            setter(tr(source))

        operation, = SPECS["combine_mattes"].parameters
        caption(self.combine_mode.setAccessibleName, operation.label)
        with QSignalBlocker(self.combine_mode):
            selected = self.combine_mode.currentData()
            self.combine_mode.clear()
            for index, (label, value) in enumerate(operation.choices):
                self.combine_mode.addItem("", value)
                caption(partial(self.combine_mode.setItemText, index), label)
            if selected is not None:
                self.combine_mode.setCurrentIndex(self.combine_mode.findData(selected))

        for kind, (form, controls, labels) in self._parameter_forms.items():
            while form.rowCount():
                form.takeRow(0)
            add_ramp = kind == "z_range"
            for parameter in SPECS[kind].parameters:
                control = controls[parameter.key]
                if isinstance(control, QCheckBox):
                    if add_ramp:
                        form.addRow(self.ramp)
                        add_ramp = False
                    caption(control.setText, parameter.label)
                    form.addRow(control)
                else:
                    name = labels[parameter.key]
                    caption(name.setText, parameter.label)
                    caption(control.setSuffix, parameter.suffix)
                    caption(control.setSpecialValueText, parameter.special_value_text)
                    form.addRow(name, control)

    def _build_inspector(self):
        self.inspector = QWidget()
        layout = QVBoxLayout(self.inspector)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(11)
        self.title = _label("Выберите ноду", "metric")
        layout.addWidget(self.title)
        self.inspector_note = _label()
        layout.addWidget(self.inspector_note)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages)
        self._pages = {}

        def page(kind):
            widget = QWidget()
            column = QVBoxLayout(widget)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(10)
            self.pages.addWidget(widget)
            self._pages[kind] = widget
            return column

        page(None)
        matte = page("matte")
        self.matte_objects = QComboBox()
        self.matte_objects.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.matte_objects.setMinimumContentsLength(14)
        self.matte_objects.setAccessibleName("Объект для матте")
        self.matte_objects.activated.connect(lambda _: self._edit(object_id=self.matte_objects.currentData()))
        matte.addWidget(self.matte_objects)
        open_matte = QPushButton("Открыть матте объекта")
        open_matte.clicked.connect(lambda: self.matte_requested.emit(self.matte_objects.currentData()))
        matte.addWidget(open_matte)

        combine = page("combine_mattes")
        self.combine_mode = QComboBox()
        self.combine_mode.setProperty("dynamicNodeCatalog", True)
        self.combine_mode.activated.connect(lambda _: self._edit(operation=self.combine_mode.currentData()))
        combine.addWidget(self.combine_mode)

        refine = page("refine")
        self.refine_edits = QCheckBox()
        self.refine_edits.toggled.connect(lambda value: self._edit(use_project_edits=value))
        self.shift = _spin(-REFINE_LIMIT, REFINE_LIMIT, 2, .25)
        self.feather = _spin(0., REFINE_LIMIT, 2, .25)
        refine_form = self._parameter_form(refine, use_project_edits=self.refine_edits,
                                           shift=self.shift, feather=self.feather)
        self.shift.valueChanged.connect(lambda value: self._edit(shift=value))
        self.feather.valueChanged.connect(lambda value: self._edit(feather=value))

        depth = page("depth")
        self.build_depth = QPushButton("Рассчитать карту глубины", objectName="primary")
        self.build_depth.clicked.connect(self.depth_requested)
        depth.addWidget(self.build_depth)

        z_range = page("z_range")
        self.near, self.far, self.softness = (_spin(0., Z_LIMIT, Z_PRECISION, .01, cls=ZField) for _ in range(3))
        for control in (self.near, self.far, self.softness):
            control.valueChanged.connect(self._manual_z_range)
        self.ramp = ZRangeRamp()
        self.ramp.setToolTip("Перетащите границы диапазона Z")
        self.ramp.committed.connect(self._commit_z_range)
        self.invert = QCheckBox()
        self.invert.toggled.connect(lambda value: self._edit(invert=value))
        self.auto_z = QCheckBox()
        self.auto_z.toggled.connect(self._change_auto)
        z_form = self._parameter_form(z_range, near=self.near, far=self.far, softness=self.softness,
                                     invert=self.invert, auto=self.auto_z)
        self._parameter_forms = {"refine": refine_form, "z_range": z_form}
        self._reload_parameter_forms()
        self.units = _label()
        z_range.addWidget(self.units)
        self.z_input = DepthThumbnail()
        self.z_input_title = _label("Вход Z")
        z_range.addWidget(self.z_input)
        z_range.addWidget(self.z_input_title)
        self.z_input.hide()
        self.z_input_title.hide()

        png = page("png")
        self.export_png = QPushButton("Экспорт PNG по диапазону", objectName="primary")
        self.export_png.clicked.connect(lambda: self.export_requested.emit(self.canvas.selected_id))
        png.addWidget(self.export_png)

        self.restore_parameters = QPushButton("Сбросить параметры")
        self.restore_parameters.setToolTip("Вернуть значения по умолчанию для выбранной ноды. Действие можно отменить.")
        self.restore_parameters.clicked.connect(self._reset_selected_parameters)
        layout.addWidget(self.restore_parameters)
        self.pin_button = QPushButton("Показать выход")
        self.pin_button.clicked.connect(self._pin_selected)
        layout.addWidget(self.pin_button)
        layout.addStretch(1)
        self._show_inspector()

    def _reset_selected_parameters(self):
        if self.restore_parameters.isEnabled() and self.canvas.selected_id is not None:
            self.commit_graph(self.graph.reset_parameters(self.canvas.selected_id))

    def mount_transport(self, transport):
        self.viewer_layout.addWidget(transport)

    def set_project(self, project, workspace=None):
        self.project = project
        self._load_error = self._context = self._renderer = self._depth_status = None
        self._graph_available = False
        self._objects = ()
        self._index = 0
        self._need_fit = True
        self._desired = None
        self._source_thumbnail = QImage()
        self._set_preview_note("")
        graph = Graph()
        if project is not None:
            try:
                graph = self._read_graph(project)
            except (OSError, ValueError) as exc:
                self._load_error = error_text(exc)
            else:
                self._graph_available = True
        view = workspace or {}
        self._pinned = view.get("node_preview") if isinstance(view.get("node_preview"), str) else None
        self._pinned_output = view.get("node_preview_output")
        if _node(graph, self._pinned) is None:
            if self._pinned in graph.legacy_previews:
                restored = graph.legacy_preview(self._pinned)
            else:
                restored = graph.legacy_preview(None) or self._default_preview(graph)
            self._pinned, self._pinned_output = restored or (None, None)
        self._set_mode(view.get("node_preview_mode", self.default_mode), request=False)
        self._set_graph(graph)
        self.canvas.select_node("z_range" if _node(graph, "z_range") else None)
        self.plate.set_content(QImage(), None, None, None, set())
        self.plate.set_object_matte(None, ())
        self.plate.hand.setChecked(False)
        self.plate.reset_navigation()
        self._show_inspector()

    def _read_graph(self, project):
        return load_graph(project)

    def _write_graph(self, graph):
        save_graph(self.project, graph)

    def workspace_values(self):
        return {"node_preview": self._pinned, "node_preview_output": self._pinned_output,
                "node_preview_mode": self._mode}

    def _default_preview(self, graph):
        if (node := _node(graph, "intersect")) is not None and node.kind == "combine_mattes":
            return node.id, "alpha"
        return None

    def set_active(self, enabled):
        self.active = enabled
        if enabled and self._need_fit:
            self._need_fit = False
            QTimer.singleShot(0, self.canvas.frame_graph)
        if not enabled:
            self._desired = None
            self._playing = False
            self._scrubbing = False

    def set_frame(self, index, *, playing=False, direction=0, loop=False, scrubbing=False, playback_bounds=None):
        self._index, self._playing = index, playing
        self._direction, self._loop, self._scrubbing = direction, loop, scrubbing
        self._playback_bounds = playback_bounds
        self._queue_preview()

    def set_idle(self, idle):
        self._idle = idle

    def update_inputs(self, solution, meter_scale, objects, edits, *, idle, depth_runtime):
        self.set_idle(idle)
        self._has_runtime = depth_runtime
        project = self.project
        key = ((id(project), project.tracking_range, id(solution), meter_scale, id(objects), id(edits))
               if project and project.frames else None)
        self.plate.allow_import = idle
        self.plate.empty_import.setEnabled(idle)
        self.plate.empty_open.setEnabled(idle)
        self.plate.navigation.setEnabled(key is not None)
        if key != self._context:
            self._objects = tuple(objects)
            self._context = key
            self._depth_status = None
            self._renderer = (NodeRenderer(project, solution, meter_scale=meter_scale, objects=objects, edits=edits)
                              if key is not None else None)
            self._source_thumbnail = QImage()
        self._show_inspector()
        self._update_node_labels()
        self._queue_preview()

    def depth_saved(self):
        self._context = None

    def _build_preview_controls(self, bar):
        self.mode_buttons = QButtonGroup(self)
        for caption, mode, _glyph in self.preview_modes:
            button = QToolButton(text=caption, checkable=True)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self.mode_buttons.addButton(button)
            button.clicked.connect(lambda _checked=False, value=mode: self._select_preview_mode(value))
            bar.addWidget(button)

    def _refresh_preview_controls(self):
        for control, (_caption, _mode, glyph) in zip(self.mode_buttons.buttons(), self.preview_modes):
            if glyph:
                control.setIcon(icon(glyph, 15))

    def refresh_appearance(self):
        for setter, source in self._parameter_captions:
            setter(tr(source))
        self._translate_preview_note()
        self.plate.refresh_icons()
        self.plate.update()
        self.graph_navigation.refresh_appearance()
        self.restore_parameters.setIcon(icon("loop", 15))
        self.add.setIcon(icon("add", 16))
        self._update_library_toggle()
        self.refresh_library()
        self._refresh_preview_controls()
        self.canvas.refresh_appearance()
        self._update_node_labels()
        self._show_inspector()

    def commit_graph(self, graph, *, record=True):
        before = self.graph
        if not self._graph_available or not self._idle or before == graph:
            self.canvas.set_graph(before if self._graph_available else None)
            return False
        try:
            self._write_graph(graph)
        except (OSError, ValueError) as exc:
            self.canvas.set_graph(before)
            self.error.emit(error_text(exc))
            return False
        self._set_graph(graph)
        if record:
            self.graph_changed.emit(before, graph)
        return True

    def _set_graph(self, graph):
        self.graph = graph
        target = _node(graph, self._pinned)
        if self._pinned is not None and target is None:
            self._pinned, self._pinned_output = self._default_preview(graph) or (None, None)
            target = _node(graph, self._pinned)
        if target is None or not any(port.key == self._pinned_output for port in SPECS[target.kind].outputs):
            self._pinned_output = None
        self.canvas.set_graph(graph if self._graph_available else None)
        self._update_node_labels()
        self._show_inspector()
        self._queue_preview()

    def _update_node_labels(self):
        labels = {}
        for node in self.graph.nodes:
            if node.kind == "matte":
                ident = node.params["object_id"]
                obj = self._matte_object(ident)
                labels[node.id] = obj.name if obj else tr("Выберите объект")
            elif node.kind == "footage" and self._renderer is not None:
                labels[node.id] = tr("Без дисторсии" if self._renderer.space(self._index) == "undistorted"
                                     else "Исходный кадр")
        self.canvas.set_subtitles(labels)
        self.canvas.set_preview_node(self._pinned)
        target = _node(self.graph, self._pinned)
        self.preview_label.setText(tr("Выход · {0}", tr(SPECS[target.kind].title)) if target else "")

    def _matte_object(self, ident):
        if ident:
            return next((obj for obj in self._objects if obj.id == ident), None)
        if self.project and self.project.frames:
            return next((obj for obj in self._objects if obj.matches(*self.project.tracking_range)),
                        self._objects[0] if self._objects else None)
        return None

    def _selected_changed(self, _ident):
        self._source_thumbnail = QImage()
        self._show_inspector()
        self._queue_preview()

    def _show_inspector(self):
        node = _node(self.graph, self.canvas.selected_id)
        editable = self._graph_available and self._idle
        has_frames = self._renderer is not None
        self.canvas.setEnabled(editable)
        self.add.setEnabled(editable)
        self.node_library.setEnabled(editable)
        self.graph_navigation.setEnabled(self._graph_available)
        self.pages.setEnabled(editable)
        self.restore_parameters.setVisible(node is not None)
        self.restore_parameters.setEnabled(editable and node is not None
                                           and any(node.params[param.key] != param.default
                                                   for param in SPECS[node.kind].parameters))
        self.pin_button.setVisible(node is not None)
        self.pin_button.setEnabled(has_frames and node is not None)
        self.title.setText(tr(SPECS[node.kind].title) if node else tr("Выберите ноду"))
        self.pages.setCurrentWidget(self._pages.get(node.kind if node else None, self._pages[None]))
        note = self._load_error or ""
        if isinstance(note, Message):
            note = note.render()
        if node is None:
            if not note:
                note = tr("Откройте проект для работы с нодами." if self.project is None else
                          "Выберите ноду на графе, чтобы настроить её.")
        elif node.kind == "matte":
            self._update_matte_objects(self.matte_objects, node.params["object_id"])
            obj = self._matte_object(node.params["object_id"])
            if obj and has_frames and obj.matches(*self.project.tracking_range):
                note = tr("Матте готово · кадры {0}–{1}", obj.take.first + 1, obj.take.last + 1)
            else:
                note = tr("Подготовьте матте объекта на вкладке «Матте».")
        elif node.kind == "refine":
            with QSignalBlocker(self.shift), QSignalBlocker(self.feather), QSignalBlocker(self.refine_edits):
                self.shift.setValue(node.params["shift"])
                self.feather.setValue(node.params["feather"])
                self.refine_edits.setChecked(node.params["use_project_edits"])
        elif node.kind == "depth":
            status = self._depth_status
            if status:
                note = tr("Глубина готова · кадры {0}–{1}", status.first + 1, status.last + 1)
            elif has_frames and not self._has_runtime:
                note = tr("Для глубины по видео запустите Setup-Passes.ps1 -Depth.")
            else:
                note = tr("Video Depth Anything обрабатывает весь выбранный диапазон кадров.")
            connected = self.graph.source(node.id, "image") is not None
            self.build_depth.setEnabled(has_frames and self._has_runtime and connected)
        elif node.kind == "z_range":
            self._update_z_controls(node)
            if self.graph.source(node.id, "z") is None:
                note = tr("Подключите Z к карте глубины.")
        elif node.kind == "combine_mattes":
            self.combine_mode.setCurrentIndex(self.combine_mode.findData(node.params["operation"]))
            if node.params["operation"] == "intersect":
                note = tr("Умножает альфу A на альфу B.")
        elif node.kind == "png":
            linked = self.graph.source(node.id, "alpha") is not None
            self.export_png.setEnabled(linked and has_frames)
            note = tr("PNG 16 бит · один файл на кадр выбранного диапазона.")
        elif node.kind == "footage":
            note = tr("Кадр футажа в том же пространстве оптики, что матте и глубина.")
        self.inspector_note.setText(note)
        self.inspector_note.setVisible(bool(note))

    def _update_matte_objects(self, combo, ident):
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItem(tr("Первый доступный объект"), "")
            for obj in self._objects:
                combo.addItem(obj.name, obj.id)
            if ident and combo.findData(ident) < 0:
                combo.addItem(tr("Объект отсутствует"), ident)
            combo.setCurrentIndex(combo.findData(ident))

    def _update_z_controls(self, node):
        params = node.params
        status = self._depth_status if _depth_source(self.graph, node.id) is not None else None
        limits = status.limits if status and len(status.limits) == 2 else (0., 1.)
        low, high = (round(float(value), Z_PRECISION) for value in limits)
        if not all(isfinite(value) for value in (low, high)) or not 0 <= low < high <= Z_LIMIT:
            low, high = 0., 1.
        near, far = (low, high) if params["auto"] else (params["near"], params["far"])
        near = min(round(near, Z_PRECISION), Z_LIMIT - Z_STEP)
        far = max(round(far, Z_PRECISION), near + Z_STEP)
        with (QSignalBlocker(self.near), QSignalBlocker(self.far), QSignalBlocker(self.softness),
              QSignalBlocker(self.auto_z), QSignalBlocker(self.invert)):
            self.near.setMaximum(Z_LIMIT)
            self.far.setMinimum(0.)
            self.near.setValue(near)
            self.far.setValue(far)
            self.near.setMaximum(far - Z_STEP)
            self.far.setMinimum(near + Z_STEP)
            self.softness.setValue(params["softness"])
            self.auto_z.setChecked(params["auto"])
            self.invert.setChecked(params["invert"])
            step = max(Z_STEP, min(1., (high - low) / 100.))
            for control in (self.near, self.far, self.softness):
                control.setSingleStep(step)
        self.ramp.set_values((min(near, low), max(far, high)), (near, far))
        self.units.setText(tr(DEPTH_UNITS.get(status.units, "")) if status else "")
        self._show_depth_thumb()

    def _show_depth_thumb(self):
        present = not self._source_thumbnail.isNull()
        self.z_input.set_image(self._source_thumbnail)
        self.z_input.setVisible(present)
        self.z_input_title.setVisible(present)

    def _manual_z_range(self, *_):
        self._commit_z_range(self.near.value(), self.far.value())

    def _commit_z_range(self, near, far):
        self._edit(near=near, far=far, softness=self.softness.value(), auto=False)

    def _change_auto(self, auto):
        if auto:
            self._edit(auto=True)
        else:
            self._manual_z_range()

    def _edit(self, **params):
        ident = self.canvas.selected_id
        if ident is None or not self._idle:
            return
        try:
            graph = self.graph.edit(ident, **params)
        except (KeyError, ValueError) as exc:
            self._show_inspector()
            self.error.emit(error_text(exc))
            return
        if not self.commit_graph(graph):
            self._show_inspector()

    def _pin_selected(self):
        self._preview_node(self.canvas.selected_id)

    def _preview_node(self, ident):
        node = _node(self.graph, ident)
        if node is None:
            return
        self._pinned = ident
        self._pinned_output = None
        self._update_node_labels()
        self._set_mode(_output_type(self.graph, node))

    def _set_mode(self, mode, *, request=True):
        modes = [key for _caption, key, _glyph in self.preview_modes]
        self._mode = mode if mode in modes else self.default_mode
        self.mode_buttons.buttons()[modes.index(self._mode)].setChecked(True)
        if request:
            self._queue_preview()

    def _select_preview_mode(self, mode):
        self._set_mode(mode)

    def _queue_preview(self):
        if self._closed or not self.active or self._renderer is None:
            return
        width, height = self.plate.decode_canvas_size()
        extent = round(max(width, height) * self.plate.devicePixelRatioF())
        max_side = min(max(self.project.image_size), 1920, max(320, ((extent + 63) // 64) * 64))
        selected = _node(self.graph, self.canvas.selected_id)
        range_id = selected.id if selected and selected.kind == "z_range" else None
        depth_id = (_depth_source(self.graph, self._pinned) or
                    next((n.id for n in self.graph.nodes if n.kind == "depth"), None))
        if self._pinned is None and self._mode == "depth" and selected and selected.kind in ("depth", "z_range"):
            depth_id = _depth_source(self.graph, selected.id) or depth_id
        wanted = PreviewRequest(self._renderer, self.graph, self._index, self._pinned, range_id, depth_id,
                                 self._mode, max_side)
        if 0 <= self._index < len(self.project.frames):
            self._desired = wanted
            self._start_preview()

    def _start_preview(self):
        if not self._closed and self._future is None and self._desired is not None and self._desired != self._submitted:
            self._submitted = self._desired
            self._future = self._pool.submit(self._render_request, self._submitted)
            self._future.add_done_callback(self._notify_preview)

    def _notify_preview(self, _future):
        try:
            self._preview_ready.emit()
        except RuntimeError:
            pass  # The window was closed while the frame was decoding.

    def _finish_preview(self):
        if self._future is None or not self._future.done():
            return
        future, self._future = self._future, None
        sent, wanted = self._submitted, self._desired
        compatible = (sent is not None and (self._playing or self._scrubbing) and wanted is not None
                      and sent == replace(wanted, index=sent.index))
        if self.active and wanted is not None and (sent == wanted or compatible):
            try:
                result = future.result()
            except Exception as exc:
                result = PreviewResult(QImage(), QImage(), note=error_text(exc))
            self._present(sent, result)
        else:
            self._submitted = None
        self._start_preview()

    def _render_request(self, request):
        return _render_preview(request)

    def _set_preview_note(self, message):
        self._preview_message = message
        self._translate_preview_note()
        self.preview_note.setVisible(bool(message))

    def _translate_preview_note(self):
        text = render_text(self._preview_message or "")
        if text != self.preview_note.text():
            self.preview_note.setText(text)

    def _present(self, request, result):
        size = self.project.image_size if self.project.frames else (1, 1)
        self.plate.set_content(result.image, None, None, None, set(), size)
        self.plate.set_object_matte(result.alpha, ())
        self._set_preview_note(self._load_error or result.note)
        self._source_thumbnail = result.depth_thumb
        status_changed = result.depth_status != self._depth_status
        self._depth_status = result.depth_status
        if status_changed:
            self._show_inspector()
        else:
            self._show_depth_thumb()
        self._update_node_labels()
        self.frame_presented.emit(request.index)

    def preview_futures(self):
        return (self._future,) if self._future is not None else ()

    def shutdown(self):
        self._closed = True
        self._desired = None
        self._pool.shutdown(wait=False, cancel_futures=True)
