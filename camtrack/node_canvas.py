"""The node editor's interactive scene, backed by project graph snapshots."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from html import escape
from math import floor

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor, QContextMenuEvent, QCursor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPainterPathStroker,
    QPen, QPolygonF, QTransform,
)
from PySide6.QtWidgets import (
    QApplication, QFrame, QGraphicsItem, QGraphicsPathItem, QGraphicsScene, QGraphicsView, QHBoxLayout,
    QLabel, QMenu, QStyle, QToolButton, QWidget,
)

from .graph_layout import vertical_positions
from .i18n import tr
from .node_graph import SPECS
from .node_library import populate_node_menu
from .theme import theme_colors
from .ui_icons import icon
from .ui_profile import ProfileText

_PORT_LABELS = {"image": "Изображение", "matte": "Матте", "depth": "Глубина", "any": "Любой тип",
                "camera": "Камера", "tracks": "2D-треки", "tracking_mask": "Маска трекинга",
                "splats": "Сплаты", "mesh": "Меш"}
_PORT_COLORS = {
    "image": ("#b9c4d1", "#536172"),
    "matte": ("#55d4c7", "#227e78"),
    "depth": ("#beaae9", "#7154ac"),
    "camera": ("#e3b773", "#9c5e22"),
    "tracks": ("#80b8eb", "#386b9e"),
    "tracking_mask": ("#a9cb77", "#4e792a"),
    "splats": ("#df9aae", "#8b4262"),
    "mesh": ("#9dce93", "#457745"),
}
_NUDGE = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
_THUMBNAIL_TYPES = frozenset(("image", "matte", "depth", "tracking_mask"))


def _thumbnail_output(spec):
    return next((port for port in spec.outputs if port.type in _THUMBNAIL_TYPES and not port.explicit_preview), None)


def _label_font(pixels, weight=QFont.Weight.Normal):
    font = QFont("Segoe UI")
    font.setPixelSize(pixels)
    font.setWeight(weight)
    return font


_SOCKET_FONT = _label_font(12)
_TITLE_FONT = _label_font(14, QFont.Weight.DemiBold)
_SUBTITLE_FONT = _label_font(11)


def _port_color(kind):
    colors = theme_colors()
    if kind not in _PORT_COLORS:
        return QColor(colors["muted"])
    light = QColor(colors["canvas"]).lightness() > 128
    return QColor(_PORT_COLORS[kind][light])


def _curve(start, end, *, vertical=False):
    distance = end.y() - start.y() if vertical else end.x() - start.x()
    handle = max(28., abs(distance) * .48)
    tangent = QPointF(0., handle) if vertical else QPointF(handle, 0.)
    path = QPainterPath(start)
    path.cubicTo(start + tangent, end - tangent, end)
    return path


def _compatible_pair(outputs, inputs):
    matches = ((output, receiving) for receiving in inputs for output in outputs
               if receiving.type in (output.type, "any"))
    return min(matches, key=lambda pair: (pair[1].optional, pair[1].type == "any"), default=None)


def _pair_at_port(port, from_output, kind):
    spec = SPECS[kind]
    if from_output:
        return _compatible_pair((port,), spec.inputs)
    return _compatible_pair(spec.outputs, (port,))


def _link_new_node(graph, selected_id):
    selected = graph.node(selected_id)
    added = graph.nodes[-1]
    selected_spec, added_spec = SPECS[selected.kind], SPECS[added.kind]
    forward = _compatible_pair(selected_spec.outputs, added_spec.inputs)
    if forward is not None:
        output, receiving = forward
        return graph.connect(selected.id, output.key, added.id, receiving.key)
    free = [port for port in selected_spec.inputs if graph.source(selected.id, port.key) is None]
    backward = _compatible_pair(added_spec.outputs, free)
    if backward is not None:
        output, receiving = backward
        return graph.connect(added.id, output.key, selected.id, receiving.key)
    return graph


class _Socket(QGraphicsItem):
    TAB_OVERHANG = 6

    def __init__(self, card, port, output):
        super().__init__(card)
        self.port, self.output = port, output
        self.card = card
        self.linked_type = None
        self._terminal = QRectF()
        self._visible_label = ""
        self.setZValue(1)

    def refresh_text(self):
        caption = "Выход · {0} ({1})" if self.output else "Вход · {0} ({1})"
        if self.port.optional:
            caption = "Необязательный вход · {0} ({1})"
        full_label = tr(self.port.label)
        default_image = (self.port.type == "image" and self.port.label == "Изображение"
                         and not isinstance(self.port.label, ProfileText))
        self.label = "RGB" if default_image else full_label
        self.label_width = QFontMetrics(_SOCKET_FONT).horizontalAdvance(self.label)
        self.setToolTip(tr(caption, full_label, tr(_PORT_LABELS[self.port.type])))

    def set_label_width(self, limit):
        metrics = QFontMetrics(_SOCKET_FONT)
        label = metrics.elidedText(self.label, Qt.TextElideMode.ElideRight, limit) if limit else ""
        terminal = QRectF()
        if label:
            if self.card.canvas.vertical:
                width = metrics.horizontalAdvance(label) + 8
                terminal = QRectF(-width / 2, -21 if self.output else 6, width, 15)
            else:
                reach = metrics.horizontalAdvance(label) + 14
                terminal = QRectF(-reach if self.output else -self.TAB_OVERHANG, -8.5, reach + self.TAB_OVERHANG, 17)
        if terminal != self._terminal:
            self.prepareGeometryChange()
            self._terminal = terminal
        self._visible_label = label
        self.update()

    def boundingRect(self):
        return QRectF(-10, -10, 20, 20).united(self._terminal.adjusted(-1, -1, 1, 1))

    def paint(self, painter, _option, _widget=None):
        colors = theme_colors()
        canvas = self.card.canvas
        tint = _port_color(self.linked_type or self.port.type)
        if self._visible_label:
            painter.setPen(QPen(QColor(colors["border"]), 1))
            painter.setBrush(QColor(colors["surface"]))
            painter.drawRoundedRect(self._terminal, 3.5, 3.5)
            if canvas.vertical:
                label = self._terminal
                alignment = Qt.AlignmentFlag.AlignCenter
            else:
                inset = self.TAB_OVERHANG + 9
                label = self._terminal.adjusted(5, 0, -inset, 0) if self.output else self._terminal.adjusted(inset, 0, -5, 0)
                alignment = Qt.AlignmentFlag.AlignVCenter
            painter.setFont(_SOCKET_FONT)
            painter.setPen(QColor(colors["text"]))
            painter.drawText(label, alignment, self._visible_label)
        border = QColor(colors["base"]) if self.linked_type else tint
        if self in (canvas._origin, canvas._destination):
            border = QColor(colors["primary"] if canvas._matching_types() else colors["chart_gap"])
        painter.setPen(QPen(border, 1.5))
        painter.setBrush(tint if self.linked_type else QColor(colors["surface"]))
        painter.drawEllipse(QPointF(), 4.8, 4.8)


class _CompactButton(QGraphicsItem):
    SIZE = 18

    def __init__(self, card):
        super().__init__(card)
        self.card = card
        self._pressed = False
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setZValue(2)

    def boundingRect(self):
        return QRectF(0, 0, self.SIZE, self.SIZE)

    def paint(self, painter, option, _widget=None):
        colors = theme_colors()
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        rect = self.boundingRect()
        painter.setPen(QPen(QColor(colors["line"]), 1))
        painter.setBrush(QColor(colors["surface"] if hovered else colors["base"]))
        painter.drawRoundedRect(rect.adjusted(.5, .5, -.5, -.5), 3, 3)
        center = rect.center()
        tip = 2 if self.card.node.compact else -2
        painter.setPen(QPen(QColor(colors["text"] if hovered else colors["muted"]), 1.5,
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPolyline(QPolygonF([center + QPointF(-4, -tip), center + QPointF(0, tip),
                                        center + QPointF(4, -tip)]))

    def mousePressEvent(self, event):
        self._pressed = True
        event.accept()

    def mouseDoubleClickEvent(self, event):
        event.accept()

    def mouseReleaseEvent(self, event):
        pressed, self._pressed = self._pressed, False
        event.accept()
        if pressed and self.boundingRect().contains(event.pos()):
            card = self.card
            card.canvas._edit(card.canvas.graph.set_compact, card.node.id, not card.node.compact)


class _Card(QGraphicsItem):
    WIDTH = 160
    HEADER = 30
    PORT_STEP = 20
    VERTICAL_PORT_BAND = 23
    THUMBNAIL_BAND = 44
    TITLE_LEFT = 38
    TITLE_RIGHT = 36

    @classmethod
    def terminals_top(cls, spec, *, compact=False):
        if compact:
            return 0
        return cls.HEADER + (cls.THUMBNAIL_BAND if _thumbnail_output(spec) else 0)

    @classmethod
    def dimensions(cls, spec, name="", *, compact=False, vertical=False):
        title_width = QFontMetrics(_TITLE_FONT).horizontalAdvance(name or tr(spec.title))
        width = max(cls.WIDTH, min(258, cls.TITLE_LEFT + title_width + cls.TITLE_RIGHT))
        if vertical:
            height = cls.terminals_top(spec) + cls.VERTICAL_PORT_BAND * (bool(spec.inputs) + bool(spec.outputs))
            return width, 36 if compact else height
        body = cls.PORT_STEP * max(len(spec.inputs), len(spec.outputs)) + 8
        height = max(36, body) if compact else cls.terminals_top(spec) + max(24, body)
        return width, height

    @classmethod
    def socket_y(cls, spec, height, count, index, *, compact=False):
        top = cls.terminals_top(spec, compact=compact)
        return (top + height) / 2 + (index - (count - 1) / 2) * cls.PORT_STEP

    @classmethod
    def socket_position(cls, spec, width, height, index, *, output, compact=False, vertical=False):
        count = len(spec.outputs if output else spec.inputs)
        if vertical:
            return QPointF(width * (index + .5) / count, height if output else 0)
        return QPointF(width if output else 0, cls.socket_y(spec, height, count, index, compact=compact))

    def __init__(self, canvas, node, position):
        super().__init__()
        self.canvas, self.node = canvas, node
        self.spec = SPECS[node.kind]
        self.thumbnail_output = _thumbnail_output(self.spec)
        self.width, self.height = self.dimensions(self.spec, node.name, compact=node.compact, vertical=canvas.vertical)
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(1)
        self.setPos(*position)
        self.inputs = {port.key: _Socket(self, port, False) for port in self.spec.inputs}
        self.outputs = {port.key: _Socket(self, port, True) for port in self.spec.outputs}
        self.compact_button = _CompactButton(self)
        self.refresh_appearance()

    def refresh_appearance(self):
        spec = SPECS[self.node.kind]
        if spec is not self.spec:
            self.spec = spec
            self.thumbnail_output = _thumbnail_output(spec)
            for ports, sockets in ((spec.inputs, self.inputs), (spec.outputs, self.outputs)):
                for port in ports:
                    sockets[port.key].port = port
        self.tint = _port_color(self.spec.outputs[0].type if self.spec.outputs else "image")
        self.pixmap = icon(self.spec.icon, 18, self.tint.name()).pixmap(18, 18)
        for socket in (*self.inputs.values(), *self.outputs.values()):
            socket.refresh_text()
        self.refresh_layout()

    def refresh_layout(self):
        compact = self.node.compact
        vertical = self.canvas.vertical
        type_name = tr(self.spec.title)
        self.title = self.node.name or type_name
        detail = f"<br>{escape(type_name)}" if self.node.name else ""
        gesture = tr("Двойной щелчок показывает результат ноды.")
        self.setToolTip(f"<qt>{escape(self.title)}{detail}<br>{escape(gesture)}</qt>")
        width, height = self.dimensions(self.spec, self.node.name, compact=compact, vertical=vertical)
        if (width, height) != (self.width, self.height):
            self.prepareGeometryChange()
            self.width, self.height = width, height
        button = self.compact_button
        header = height if compact else self.HEADER
        button.setPos(width - button.SIZE - 12, self._title_top() + (header - button.SIZE) / 2)
        button.setToolTip(tr("Развернуть ноду" if compact else "Свернуть ноду"))
        button.update()
        # Leave a gap between facing terminal labels even when a module supplies long port names.
        sides = (self.inputs, self.outputs)
        label_widths = [max((socket.label_width for socket in ports.values()), default=0) for ports in sides]
        capacity = width - (42 if self.inputs and self.outputs else 24)
        for side, ports in enumerate(sides):
            limit = capacity - min(label_widths[1 - side], capacity // 2)
            if vertical and ports:
                limit = max(0, width // len(ports) - 12)
            for index, socket in enumerate(ports.values()):
                socket.set_label_width(0 if compact else limit)
                socket.setPos(self.socket_position(self.spec, width, height, index, output=bool(side),
                                                    compact=compact, vertical=vertical))
        self.canvas._update_wires(self.node.id)
        self.update()

    def boundingRect(self):
        return QRectF(-1, -1, self.width + 2, self.height + 2)

    def _title_top(self):
        return self.VERTICAL_PORT_BAND if self.canvas.vertical and self.inputs and not self.node.compact else 0

    def thumbnail_rect(self):
        return QRectF(8, self._title_top() + self.HEADER + 5, self.width - 16, self.THUMBNAIL_BAND - 7)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            if not self.canvas._rebuilding:
                self.canvas._moved_cards.add(self.node.id)
            self.canvas._update_wires(self.node.id)
        return super().itemChange(change, value)

    def paint(self, painter, _option, _widget=None):
        colors = theme_colors()
        selected = self.isSelected()
        compact = self.node.compact
        frame = QPainterPath()
        frame.addRoundedRect(QRectF(0, 0, self.width, self.height), 6, 6)
        painter.fillPath(frame, QColor(colors["raised"]))
        header = self.height if compact else self.HEADER
        top = self._title_top()
        if not compact:
            painter.save()
            painter.setClipPath(frame)
            title_rect = QRectF(0, top, self.width, header)
            painter.fillRect(title_rect, QColor(colors["surface"]))
            tint = QColor(self.tint)
            tint.setAlpha(16)
            painter.fillRect(title_rect, tint)
            painter.setPen(QPen(QColor(colors["border"]), 1))
            painter.drawLine(QPointF(0, top + header), QPointF(self.width, top + header))
            painter.restore()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.node.id == self.canvas._active_job:
            light = QColor(colors["raised"]).lightness() > 128
            painter.setPen(QPen(QColor("#167843" if light else "#55d88d"), 2))
        else:
            painter.setPen(QPen(QColor(colors["primary"] if selected else colors["border"]), 2 if selected else 1))
        painter.drawPath(frame)

        if self.node.id == self.canvas._preview_node:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors["primary"]))
            painter.drawEllipse(QPointF(7, top + header / 2), 2.5, 2.5)
        painter.drawPixmap(QPointF(13, top + (header - 18) / 2), self.pixmap)
        subtitle = "" if compact else self.canvas._subtitles.get(self.node.id, "")
        title_y = top + header / 2 - (5.5 if subtitle else 0)
        self._text(painter, title_y, self.title, colors["strong"], _TITLE_FONT)
        if subtitle:
            self._text(painter, title_y + 13, subtitle, colors["muted"], _SUBTITLE_FONT)
        if not compact and self.thumbnail_output:
            self._paint_thumbnail(painter, colors)

    def _paint_thumbnail(self, painter, colors):
        rect = self.thumbnail_rect()
        frame = QPainterPath()
        frame.addRoundedRect(rect, 4, 4)
        image = self.canvas._thumbnails.get(self.node.id)
        painter.fillPath(frame, QColor(colors["base"]))
        if image is not None:
            scale = min(rect.width() / image.width(), rect.height() / image.height())
            target = QRectF(0, 0, image.width() * scale, image.height() * scale)
            target.moveCenter(rect.center())
            painter.save()
            painter.setClipPath(frame)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, image)
            painter.restore()
        painter.strokePath(frame, QPen(QColor(colors["line"]), 1))

    def _text(self, painter, y, text, color, font):
        painter.setFont(font)
        painter.setPen(QColor(color))
        width = self.width - self.TITLE_LEFT - self.TITLE_RIGHT
        text = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width)
        painter.drawText(QRectF(self.TITLE_LEFT, y - 10, width, 20), Qt.AlignmentFlag.AlignVCenter, text)


class _Wire(QGraphicsPathItem):
    def __init__(self, link, output, input_socket):
        super().__init__()
        self.link, self.output, self.input = link, output, input_socket
        self._pick_width = 12.
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        output.linked_type = input_socket.linked_type = output.port.type
        self.update_path()
        self.refresh_appearance()

    def update_path(self):
        self.setPath(_curve(self.output.scenePos(), self.input.scenePos(), vertical=self.output.card.canvas.vertical))

    def refresh_appearance(self):
        self.setToolTip(tr("Щёлкните по связи для выбора. Нажмите Delete для удаления."))
        self.update()

    def set_pick_scale(self, scale):
        width = 12. / scale
        if width != self._pick_width:
            self.prepareGeometryChange()
            self._pick_width = width

    def paint(self, painter, _option, _widget=None):
        selected = self.isSelected()
        color = QColor(theme_colors()["primary"]) if selected else _port_color(self.output.port.type)
        width = 3.6 if selected else 2.2
        painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path())

    def shape(self):
        stroke = QPainterPathStroker()
        stroke.setWidth(self._pick_width)
        stroke.setCapStyle(Qt.PenCapStyle.RoundCap)
        return stroke.createStroke(self.path())

    def boundingRect(self):
        radius = self._pick_width / 2
        return self.path().controlPointRect().adjusted(-radius, -radius, radius, radius)


class GraphNavigation(QWidget):
    """Graph-specific navigation controls with a live zoom readout."""

    _tools = (
        ("zoom_out", "zoom-out", "Уменьшить граф (−)"),
        ("zoom_in", "zoom-in", "Увеличить граф (+)"),
        ("hand", "hand", "Панорамирование графа (H, средняя кнопка)"),
        ("fit", "fit", "Вписать граф (F, Home)"),
        ("actual", "actual", "Масштаб графа 100% (0)"),
    )

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self.canvas = canvas
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        for attr, _glyph, _caption in self._tools:
            control = QToolButton(objectName="previewTool")
            control.setIconSize(QSize(16, 16))
            row.addWidget(control)
            setattr(self, attr, control)
        self.zoom = QLabel(alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, objectName="muted")
        self.zoom.setMinimumWidth(44)
        row.addWidget(self.zoom)

        self.zoom_out.clicked.connect(lambda: self._invoke(lambda: canvas.zoom_by(-1)))
        self.zoom_in.clicked.connect(lambda: self._invoke(lambda: canvas.zoom_by(1)))
        self.fit.clicked.connect(lambda: self._invoke(canvas.fit_graph))
        self.actual.clicked.connect(lambda: self._invoke(canvas.actual_size))
        self.hand.setCheckable(True)
        self.hand.setChecked(canvas.hand_enabled)
        self.hand.clicked.connect(lambda: canvas.setFocus())
        self.hand.toggled.connect(canvas.set_hand)
        canvas.hand_changed.connect(self.hand.setChecked)
        canvas.zoom_changed.connect(self._update_zoom)
        self._update_zoom(canvas.zoom_percent)
        self.refresh_appearance()

    def _invoke(self, command):
        self.canvas.setFocus()
        command()

    def _update_zoom(self, value):
        self.zoom.setText(f"{value}%")

    def refresh_appearance(self):
        for attr, glyph, caption in self._tools:
            control = getattr(self, attr)
            control.setIcon(icon(glyph, 16))
            label = tr(caption)
            control.setToolTip(label)
            control.setAccessibleName(label)
        self.zoom.setAccessibleName(tr("Масштаб"))


class NodeCanvas(QGraphicsView):
    """Emit edits as new graphs. The owner saves them and installs the committed graph."""

    graph_edited = Signal(object)
    node_selected = Signal(object)
    node_preview_requested = Signal(str)
    error = Signal(object)
    zoom_changed = Signal(int)
    hand_changed = Signal(bool)
    thumbnail_targets_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.graph = None
        self.grouped_catalog = False
        self.vertical = False
        self._positions = {}
        self._cards = {}
        self._wires = defaultdict(list)
        self._wire_by_link = {}
        self._moved_cards = set()
        self._selected_id = self._preferred = self._preview_node = None
        self._active_job = None
        self._subtitles = {}
        self._thumbnails = {}
        self._origin = self._destination = self._rubber_wire = self._pan_position = None
        self._wire_press = None
        self._pan_button = None
        self._hand = False
        self._rebuilding = False
        self._auto_fit = True
        scene = QGraphicsScene(self)
        self.setScene(scene)
        scene.selectionChanged.connect(self._update_selection)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setRubberBandSelectionMode(Qt.ItemSelectionMode.IntersectsItemShape)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._update_scene_rect()

    @property
    def selected_id(self):
        return self._selected_id

    @property
    def zoom_percent(self):
        return max(1, round(self.transform().m11() * 100))

    @property
    def hand_enabled(self):
        return self._hand

    @property
    def _loaded_wires(self):
        return self._wire_by_link.values()

    def set_vertical(self, enabled):
        if self.vertical == enabled:
            return
        self.vertical = enabled
        for card in self._cards.values():
            card.refresh_layout()
        self.set_graph(self.graph, fit=True)

    def set_graph(self, graph, *, fit=False, reflow=False):
        if not reflow:
            self._cancel_wire()
        previous = self.graph
        if graph is previous and not self._moved_cards and not (fit or reflow):
            return
        if graph is None or previous is None or graph.evaluation_token is not previous.evaluation_token:
            self.set_thumbnails({})
        if graph is None:
            self.set_active_job_node(None)
        center = self.mapToScene(self.viewport().rect().center())
        nodes = graph.nodes if graph is not None else ()
        links = graph.links if graph is not None else ()
        if self.vertical and nodes:
            sizes = {node.id: _Card.dimensions(SPECS[node.kind], node.name, compact=node.compact, vertical=True)
                     for node in nodes}
            positions = vertical_positions(graph, sizes)
        else:
            positions = {node.id: (node.x, node.y) for node in nodes}
        current = {node.id: node for node in nodes}
        removed = {ident for ident, card in self._cards.items()
                   if ident not in current or current[ident].kind != card.node.kind}
        self._rebuilding = True
        try:
            links_changed = removed or previous is None or links is not previous.links
            if links_changed:
                dead = self._wire_by_link.keys() - set(links)
                dead.update(wire.link for ident in removed for wire in self._wires.get(ident, ()))
                for link in dead:
                    self._remove_wire(link)
            selected = {ident for ident in removed if self._cards[ident].isSelected()}
            for ident in removed:
                self.scene().removeItem(self._cards.pop(ident))
                self._wires.pop(ident, None)
            changed_cards = self._moved_cards.copy()
            resized_cards = set()
            for node in nodes:
                card = self._cards.get(node.id)
                if card is None:
                    card = self._cards[node.id] = _Card(self, node, positions[node.id])
                    self.scene().addItem(card)
                    card.setSelected(node.id in selected)
                    changed_cards.add(node.id)
                else:
                    if card.node is not node:
                        old = card.node
                        card.node = node
                        if old.name != node.name or old.compact != node.compact:
                            card.refresh_layout()
                            (changed_cards if old.name != node.name else resized_cards).add(node.id)
                    if card.pos() != QPointF(*positions[node.id]):
                        card.setPos(*positions[node.id])
                        changed_cards.add(node.id)
            if links_changed:
                for link in links:
                    if link not in self._wire_by_link:
                        self._add_wire(link)
                        changed_cards.add(link.source)
            self._moved_cards.clear()
            self._positions = positions
            self.graph = graph
        finally:
            self._rebuilding = False
        if removed:
            self._update_selection()
        if fit or (removed or changed_cards) and self._auto_fit and not reflow:
            bounds = self._bounds()
            self._update_scene_rect(bounds)
            if fit and self.vertical and self._cards:
                self._focus_vertical(bounds)
            else:
                self._fit_bounds(bounds)
        elif removed:
            self._update_scene_rect()
            self.centerOn(center)
        elif changed_cards or resized_cards:
            # A drag or a compact toggle within the pan area only touches nearby items.
            extent = QRectF()
            for ident in changed_cards | resized_cards:
                extent |= self._cards[ident].sceneBoundingRect()
                for wire in self._wires.get(ident, ()):
                    extent |= wire.boundingRect()
            if not self.sceneRect().contains(extent.adjusted(-128, -128, 128, 128)):
                self.setSceneRect(self.sceneRect().united(extent.adjusted(-4096, -4096, 4096, 4096)))
                self.centerOn(center)
        if not nodes:
            self.viewport().update()
        self.thumbnail_targets_changed.emit()

    def thumbnail_targets(self) -> tuple[tuple[str, str, str], ...]:
        """Request one previewable output per expanded card with a visible preview slot."""
        if not self.isVisible():
            return ()
        area = self.mapToScene(self.viewport().rect()).boundingRect()
        visible = [card for card in self.scene().items(area)
                   if (isinstance(card, _Card) and not card.node.compact and card.thumbnail_output
                       and card.mapRectToScene(card.thumbnail_rect()).intersects(area))]
        visible.sort(key=lambda card: (card.node.id != self.selected_id, card.node.id != self._preview_node,
                                       card.y(), card.x(), card.node.id))
        return tuple((card.node.id, card.thumbnail_output.key, card.thumbnail_output.type) for card in visible)

    def set_thumbnails(self, images: Mapping[str, QImage], *, pending: Iterable[str] = ()) -> None:
        """Paint current samples and keep existing images for cards still waiting for a sample."""
        previous = self._thumbnails
        snapshot = {ident: previous[ident] for ident in pending if ident in previous}
        snapshot.update(images)
        self._thumbnails = {
            ident: QImage(image) for ident, image in snapshot.items()
            if not image.isNull() and (card := self._cards.get(ident)) is not None
            and not card.node.compact and card.thumbnail_output
        }
        for ident in previous.keys() | self._thumbnails.keys():
            card = self._cards.get(ident)
            if card is None:
                continue
            before, after = previous.get(ident), self._thumbnails.get(ident)
            if before is None or after is None or before.cacheKey() != after.cacheKey():
                card.update(card.thumbnail_rect())

    def _add_wire(self, link):
        output = self._cards[link.source].outputs[link.output]
        socket = self._cards[link.target].inputs[link.input]
        wire = _Wire(link, output, socket)
        wire.set_pick_scale(self.transform().m11())
        self.scene().addItem(wire)
        self._wire_by_link[link] = wire
        self._wires[link.source].append(wire)
        self._wires[link.target].append(wire)
        output.update()
        socket.update()

    def _remove_wire(self, link):
        wire = self._wire_by_link.pop(link)
        self.scene().removeItem(wire)
        self._wires[link.target].remove(wire)
        outgoing = self._wires[link.source]
        outgoing.remove(wire)
        if not any(other.output is wire.output for other in outgoing):
            wire.output.linked_type = None
            wire.output.update()
        wire.input.linked_type = None
        wire.input.update()

    def _selection(self):
        return {item.node.id for item in self.scene().selectedItems() if isinstance(item, _Card)}

    def _link_selection(self):
        return {item.link for item in self.scene().selectedItems() if isinstance(item, _Wire)}

    def _update_selection(self):
        if self._rebuilding:
            return
        selected = self._selection()
        if self._preferred in selected:
            active = self._preferred
        elif self._selected_id in selected:
            active = self._selected_id
        else:
            active = next((ident for ident in self._cards if ident in selected), None)
        if active != self._selected_id:
            self._selected_id = active
            self.node_selected.emit(active)

    def select_node(self, ident):
        self._preferred = ident
        self._rebuilding = True
        self.scene().clearSelection()
        if ident in self._cards:
            self._cards[ident].setSelected(True)
        self._rebuilding = False
        self._update_selection()

    def set_subtitles(self, subtitles):
        for ident in self._subtitles.keys() | subtitles.keys():
            if self._subtitles.get(ident) != subtitles.get(ident) and ident in self._cards:
                self._cards[ident].update()
        self._subtitles = dict(subtitles)

    def set_preview_node(self, ident):
        if ident != self._preview_node:
            for key in (self._preview_node, ident):
                if key in self._cards:
                    self._cards[key].update()
            self._preview_node = ident

    def set_active_job_node(self, ident):
        if ident != self._active_job:
            previous, self._active_job = self._active_job, ident
            for key in (previous, ident):
                if key in self._cards:
                    self._cards[key].update()

    def refresh_appearance(self):
        resized = False
        for card in self._cards.values():
            before = card.width, card.height
            card.refresh_appearance()
            resized |= before != (card.width, card.height)
        for wire in self._loaded_wires:
            wire.refresh_appearance()
        if self.vertical and resized:
            self.set_graph(self.graph, reflow=True)
        elif resized:
            self.thumbnail_targets_changed.emit()
        self.viewport().update()

    def add_node(self, kind, position=None, *, connect=True, socket=None):
        if self.graph is None:
            return

        def candidate():
            start = position if position is not None else QPointF()
            if socket is not None:
                ident, port, from_output = socket
                output, receiving = _pair_at_port(port, from_output, kind)
                spec = SPECS[kind]
                ports = spec.inputs if from_output else spec.outputs
                index = ports.index(receiving if from_output else output)
                width, height = _Card.dimensions(spec, vertical=self.vertical)
                offset = _Card.socket_position(spec, width, height, index, output=not from_output, vertical=self.vertical)
                start = start - offset
            horizontal = QPointF() if self.vertical else start
            added = self.graph.add(kind, horizontal.x(), horizontal.y())
            node = added.nodes[-1]
            if socket is not None:
                source, target = (ident, node.id) if from_output else (node.id, ident)
                added = added.connect(source, output.key, target, receiving.key)
            elif connect and self.selected_id is not None:
                added = _link_new_node(added, self.selected_id)
            if not self.vertical and position is not None:
                return added
            wire = added.links[-1] if len(added.links) > len(self.graph.links) else None
            placed = self._new_node_position(node, wire)
            added = added.move({node.id: (placed.x(), placed.y())})
            if self.vertical:
                placed = self._new_vertical_node_position(node, wire, start if position is not None else None,
                                                         use_selection=connect)
                # Keep automatically laid-out cards in place when inserting into an existing layout.
                positions = {item.id: self._positions[item.id] for item in self.graph.nodes
                             if item.vertical_position is None}
                positions[node.id] = placed.x(), placed.y()
                added = added.move(positions, vertical=True)
            return added

        updated = self._edit(candidate)
        if updated is not None and self.graph == updated:
            ident = updated.nodes[-1].id
            self.select_node(ident)
            self.ensureVisible(self._cards[ident], 18, 18)

    def _new_node_position(self, node, wire):
        width, height = _Card.dimensions(SPECS[node.kind])
        if wire is None:
            center = QPointF() if self.vertical else self.mapToScene(self.viewport().rect().center())
            position = center - QPointF(width / 2, height / 2)
            shift = QPointF(26, 30)
        else:
            upstream = wire.source == node.id
            neighbor = self.graph.node(wire.target if upstream else wire.source)
            adjacent_width, adjacent_height = _Card.dimensions(
                SPECS[neighbor.kind], neighbor.name, compact=neighbor.compact)
            x = neighbor.x - width - 64 if upstream else neighbor.x + adjacent_width + 64
            position = QPointF(x, neighbor.y + (adjacent_height - height) / 2)
            shift = QPointF(0, height + 24)
        occupied = [QRectF(item.x, item.y, *_Card.dimensions(SPECS[item.kind], item.name, compact=item.compact))
                    .adjusted(-13, -13, 13, 13) for item in self.graph.nodes]
        while any(rect.intersects(QRectF(position.x(), position.y(), width, height)) for rect in occupied):
            position += shift
        return position

    def _new_vertical_node_position(self, node, wire, position, *, use_selection):
        width, height = _Card.dimensions(SPECS[node.kind], vertical=True)
        upstream = None
        if position is None:
            if wire is not None:
                upstream = wire.source == node.id
                neighbor = self._cards[wire.target if upstream else wire.source].sceneBoundingRect()
                y = neighbor.top() - height - 68 if upstream else neighbor.bottom() + 68
                position = QPointF(neighbor.center().x() - width / 2, y)
            else:
                viewport = self.mapToScene(self.viewport().rect()).boundingRect()
                selected = self._cards.get(self.selected_id) if use_selection else None
                if selected is not None and viewport.intersects(neighbor := selected.sceneBoundingRect()):
                    position = QPointF(neighbor.center().x() - width / 2, neighbor.bottom() + 28)
                else:
                    position = viewport.center() - QPointF(width / 2, height / 2)

        wanted = QRectF(position.x(), position.y(), width, height)
        occupied = [card.sceneBoundingRect().adjusted(-12, -12, 12, 12) for card in self._cards.values()]
        if not any(wanted.intersects(rect) for rect in occupied):
            return position

        def free_along(leading, trailing, move, *, reverse=False):
            candidate = QRectF(wanted)
            for rect in sorted(occupied, key=leading, reverse=reverse):
                if candidate.intersects(rect):
                    move(candidate, trailing(rect))
            return candidate.topLeft()

        candidates = [
            free_along(QRectF.left, QRectF.right, QRectF.moveLeft),
            free_along(QRectF.right, QRectF.left, QRectF.moveRight, reverse=True),
        ]
        if upstream is not True:
            candidates.append(free_along(QRectF.top, QRectF.bottom, QRectF.moveTop))
        if upstream is not False:
            candidates.append(free_along(QRectF.bottom, QRectF.top, QRectF.moveBottom, reverse=True))
        return min(candidates, key=lambda point: (point - position).manhattanLength())

    def _edit(self, operation, *args, **kwargs):
        try:
            updated = operation(*args, **kwargs)
        except ValueError as exc:
            self.set_graph(self.graph)
            self.error.emit(exc)
            return
        if updated != self.graph:
            self.graph_edited.emit(updated)
            if self._moved_cards:
                self.set_graph(self.graph)
            return updated
        return None

    def _update_wires(self, node_id):
        for wire in self._wires.get(node_id, ()):
            wire.update_path()

    def _bounds(self):
        return self.scene().itemsBoundingRect()

    def _update_scene_rect(self, bounds=None):
        self.setSceneRect((self._bounds() if bounds is None else bounds).adjusted(-4096, -4096, 4096, 4096))

    def _set_zoom(self, value, center):
        old_percent = self.zoom_percent
        scale_changed = self.transform().m11() != value
        if scale_changed:
            self.setTransform(QTransform.fromScale(value, value))
            for wire in self._loaded_wires:
                wire.set_pick_scale(value)
        self.centerOn(center)
        if self.zoom_percent != old_percent:
            self.zoom_changed.emit(self.zoom_percent)
        if scale_changed:
            self.thumbnail_targets_changed.emit()

    def fit_graph(self):
        self._fit_bounds(self._bounds())

    def frame_graph(self):
        bounds = self._bounds()
        if self.vertical and self._cards:
            self._focus_vertical(bounds)
        else:
            self._fit_bounds(bounds)

    def _focus_vertical(self, bounds):
        view = self.viewport().size()
        scale = min(1., max(.68, (view.width() - 32) / max(bounds.width(), 1.)))
        if view.height() <= 1 or bounds.height() * scale <= view.height() - 24:
            self._fit_bounds(bounds)
            return
        self._auto_fit = False
        card = self._cards.get(self._selected_id)
        center = (card.sceneBoundingRect().center() if card is not None else
                  QPointF(bounds.center().x(), bounds.top() + (view.height() / 2 - 16) / scale))
        self._set_zoom(scale, center)

    def _fit_bounds(self, bounds):
        self._auto_fit = True
        bounds = bounds.adjusted(-22, -18, 22, 18)
        viewport = self.viewport().size()
        if viewport.width() > 1 and viewport.height() > 1:
            value = min(1., viewport.width() / bounds.width(), viewport.height() / bounds.height())
            self._set_zoom(value, bounds.center())

    def actual_size(self):
        self._auto_fit = False
        self._set_zoom(1., self.mapToScene(self.viewport().rect().center()))

    def zoom_by(self, steps, anchor=None):
        self._auto_fit = False
        center = self.mapToScene(self.viewport().rect().center())
        position = self.mapToScene(anchor) if anchor is not None else center
        old_scale = self.transform().m11()
        scale = max(min(old_scale, .15), min(2.75, old_scale * 1.16 ** steps))
        self._set_zoom(scale, position + (center - position) * (old_scale / scale))

    def set_hand(self, enabled):
        if enabled != self._hand:
            self._hand = enabled
            if enabled:
                self._cancel_wire()
            self._update_cursor()
            self.hand_changed.emit(enabled)

    def _update_cursor(self):
        if self._pan_position is not None:
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._rubber_wire is not None:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        elif self._hand:
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.viewport().unsetCursor()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_fit:
            self.fit_graph()
        self.thumbnail_targets_changed.emit()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        if (dx or dy) and not self._rebuilding:
            self.thumbnail_targets_changed.emit()

    def showEvent(self, event):
        super().showEvent(event)
        self.thumbnail_targets_changed.emit()

    def hideEvent(self, event):
        self._cancel_wire()
        self._pan_position = None
        self._pan_button = None
        self._update_cursor()
        super().hideEvent(event)
        self.thumbnail_targets_changed.emit()

    def wheelEvent(self, event):
        amount = event.angleDelta().y() / 120 or event.pixelDelta().y() / 32
        if not amount:
            event.ignore()
            return
        self.zoom_by(amount, event.position().toPoint())
        event.accept()

    def drawBackground(self, painter, rect):
        colors = theme_colors()
        painter.fillRect(rect, QColor(colors["canvas"]))
        step = 14 * max(1, round(.7 / self.transform().m11()))
        x0, y0 = floor(rect.left() / step) * step, floor(rect.top() / step) * step
        points = QPolygonF([QPointF(x, y)
                            for y in range(y0, int(rect.bottom()) + 1, step)
                            for x in range(x0, int(rect.right()) + 1, step)])
        pen = QPen(QColor(colors["dots"]), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawPoints(points)

    def drawForeground(self, painter, rect):
        if self._cards:
            return
        text = "Откройте проект для работы с нодами." if self.graph is None else "Добавьте ноду, чтобы начать."
        painter.save()
        painter.resetTransform()
        painter.setPen(QColor(theme_colors()["muted"]))
        painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, tr(text))
        painter.restore()

    def _part_at(self, pos, kind):
        return next((item for item in self.items(pos) if isinstance(item, kind)), None)

    def _matching_types(self):
        origin, target = self._origin, self._destination
        if target is None or origin is None:
            return True
        output, socket = (origin, target) if origin.output else (target, origin)
        return output.port.type == socket.port.type or socket.port.type == "any"

    def _update_wire_drag(self, pos):
        previous = self._destination
        target = self._part_at(pos, _Socket)
        self._destination = target if target and target.output != self._origin.output else None
        if previous is not None:
            previous.update()
        if self._destination is not None:
            self._destination.update()
        self._origin.update()
        fixed = self._origin.scenePos()
        loose = self._destination.scenePos() if self._destination else self.mapToScene(pos)
        start, end = (fixed, loose) if self._origin.output else (loose, fixed)
        source = self._destination if self._destination and self._destination.output else self._origin
        color = _port_color(source.linked_type or source.port.type)
        if not self._matching_types():
            color = QColor(theme_colors()["chart_gap"])
        self._rubber_wire.setPen(QPen(color, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        self._rubber_wire.setPath(_curve(start, end, vertical=self.vertical))

    def _cancel_wire(self):
        if self._rubber_wire is None:
            return
        self.scene().removeItem(self._rubber_wire)
        for socket in (self._origin, self._destination):
            if socket is not None:
                socket.update()
        self._origin = self._destination = self._rubber_wire = self._wire_press = None
        self._update_cursor()

    def _open_picker(self, pos, socket=None):
        graph = self.graph
        if graph is None or not self.isEnabled():
            return
        position = self.mapToScene(pos)
        anchor = (socket.card.node.id, socket.port, socket.output) if socket is not None else None

        def add(kind):
            if graph is self.graph and self.isEnabled():
                self.add_node(kind, position, socket=anchor)

        menu = QMenu(self)
        accepts = (lambda kind: _pair_at_port(anchor[1], anchor[2], kind) is not None) if anchor else None
        populate_node_menu(menu, add, grouped=self.grouped_catalog, accepts=accepts)
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.viewport().mapToGlobal(pos))

    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        button = event.button()
        if self._pan_button is not None:
            event.accept()
            return
        if button == Qt.MouseButton.MiddleButton or (self._hand and button == Qt.MouseButton.LeftButton):
            self.setFocus()
            self._cancel_wire()
            self._auto_fit = False
            self._pan_position = pos
            self._pan_button = button
            self._update_cursor()
            event.accept()
            return
        if button == Qt.MouseButton.LeftButton:
            self.setFocus()
            part = self._part_at(pos, (_CompactButton, _Socket, _Card))
            if isinstance(part, _CompactButton):
                super().mousePressEvent(event)
                return
            if isinstance(part, _Socket):
                self._origin = part
                self._wire_press = pos
                self._rubber_wire = QGraphicsPathItem()
                self.scene().addItem(self._rubber_wire)
                self._update_wire_drag(pos)
                self._update_cursor()
                event.accept()
                return
            self._preferred = part.node.id if isinstance(part, _Card) else None
        super().mousePressEvent(event)
        self._update_selection()

    def mouseDoubleClickEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and self.graph is not None and not self._hand and self._pan_button is None and self._origin is None):
            pos = event.position().toPoint()
            part = self._part_at(pos, (_CompactButton, _Socket, _Card))
            if isinstance(part, _Card):
                if not part.isSelected():
                    self.select_node(part.node.id)
                self.node_preview_requested.emit(part.node.id)
            if part is not None:
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        if self._pan_position is not None:
            delta = pos - self._pan_position
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self._pan_position = pos
            event.accept()
        elif self._rubber_wire is not None:
            self._update_wire_drag(pos)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pan_button is not None:
            if event.button() == self._pan_button:
                self._pan_position = None
                self._pan_button = None
                self._update_cursor()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._rubber_wire is not None:
            pos = event.position().toPoint()
            self._update_wire_drag(pos)
            start, end = self._origin, self._destination
            dragged = (pos - self._wire_press).manhattanLength() >= QApplication.startDragDistance()
            self._cancel_wire()
            if end is not None:
                output, socket = (start, end) if start.output else (end, start)
                self._edit(self.graph.connect, output.card.node.id, output.port.key, socket.card.node.id, socket.port.key)
            elif dragged and self.viewport().rect().contains(pos) and not self.items(pos):
                self._open_picker(pos, start)
            event.accept()
            return
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and self.graph is not None:
            positions = {ident: (card.x(), card.y()) for ident in self._moved_cards
                         if (card := self._cards[ident]).pos() != QPointF(*self._positions[ident])}
            if positions:
                self._auto_fit = False
                self._edit(self.graph.move, positions, vertical=self.vertical)
            elif event.modifiers() == Qt.KeyboardModifier.NoModifier:
                self._moved_cards.clear()

    def contextMenuEvent(self, event):
        if self.graph is None or not self.isEnabled():
            return
        self._cancel_wire()
        pos = event.pos()
        if event.reason() == QContextMenuEvent.Reason.Keyboard:
            selected = self._cards.get(self._selected_id)
            path = next((item.path() for item in self.scene().selectedItems() if isinstance(item, _Wire)), None)
            if selected is not None:
                pos = self.mapFromScene(selected.sceneBoundingRect().center())
            elif path is not None:
                pos = self.mapFromScene(path.pointAtPercent(.5))
            else:
                pos = self.viewport().rect().center()
        socket = self._part_at(pos, _Socket)
        card = socket.card if socket else self._part_at(pos, _Card)
        wire = self._part_at(pos, _Wire)
        menu = QMenu(self)
        if socket and not socket.output and self.graph.source(socket.card.node.id, socket.port.key):
            menu.addAction(tr("Разорвать связь"), lambda: self._edit(self.graph.disconnect, socket.card.node.id, socket.port.key))
        elif card:
            if not card.isSelected():
                self.select_node(card.node.id)
            add = menu.addMenu(tr("Добавить ноду"))

            def add_at_card(kind):
                self.select_node(card.node.id)
                self.add_node(kind)

            populate_node_menu(add, add_at_card, grouped=self.grouped_catalog)
            menu.addAction(tr("Удалить выбранные ноды"), lambda: self._remove_selection(wires=False))
        elif wire:
            menu.addAction(tr("Разорвать связь"), lambda: self._edit(self.graph.disconnect, wire.link.target, wire.link.input))
        else:
            position = self.mapToScene(pos)
            add = menu.addMenu(tr("Добавить ноду"))
            populate_node_menu(add, lambda kind: self.add_node(kind, position), grouped=self.grouped_catalog)
            menu.addAction(tr("Вписать граф"), self.fit_graph)
            if self.vertical:
                menu.addAction(tr("Авторасстановка сверху вниз"), lambda: self._edit(self.graph.reset_vertical_positions))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.viewport().mapToGlobal(pos))
        event.accept()

    def _remove_selection(self, *, wires=True):
        selected = self._selection()
        links = self._link_selection() if wires else set()
        if self.graph is None or not (selected or links):
            return
        remaining = self.graph.remove(selected) if selected else self.graph
        self._edit(replace, remaining, links=tuple(link for link in remaining.links if link not in links))

    def event(self, event):
        if (event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Tab
                and event.modifiers() == Qt.KeyboardModifier.NoModifier and self.hasFocus() and self.graph is not None):
            pos = self.viewport().mapFromGlobal(QCursor.pos())
            self._open_picker(pos if self.viewport().rect().contains(pos) else self.viewport().rect().center())
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        key = event.key()
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if key == Qt.Key.Key_Escape:
            if self._rubber_wire is not None:
                self._cancel_wire()
            else:
                self.select_node(None)
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self._remove_selection()
        elif key in (Qt.Key.Key_F, Qt.Key.Key_Home) and modifiers == Qt.KeyboardModifier.NoModifier:
            self.fit_graph()
        elif key == Qt.Key.Key_H and modifiers == Qt.KeyboardModifier.NoModifier:
            self.set_hand(not self._hand)
        elif key == Qt.Key.Key_0 and modifiers == Qt.KeyboardModifier.NoModifier:
            self.actual_size()
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus) and not modifiers & ~Qt.KeyboardModifier.ShiftModifier:
            self.zoom_by(-1 if key == Qt.Key.Key_Minus else 1)
        elif key == Qt.Key.Key_A and modifiers == Qt.KeyboardModifier.ControlModifier:
            self._rebuilding = True
            for item in (*self._cards.values(), *self._loaded_wires):
                item.setSelected(True)
            self._rebuilding = False
            self._update_selection()
        elif key in _NUDGE and (selected := self._selection()):
            dx, dy = _NUDGE[key]
            step = 12 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
            positions = {ident: (self._cards[ident].x() + dx * step, self._cards[ident].y() + dy * step)
                         for ident in selected}
            self._auto_fit = False
            self._edit(self.graph.move, positions, vertical=self.vertical)
        else:
            super().keyPressEvent(event)
            return
        event.accept()
