"""Small independent control strips for the shot and 3D viewports."""

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QActionGroup, QPainter
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QMenu, QSpinBox,
    QToolButton, QWidget, QWidgetAction,
)

from .i18n import tr
from .ui_icons import icon


SHAPES = (("Круг", "circle"), ("Квадрат", "square"), ("Ромб", "diamond"))


def point_display_style(value, inherited=None):
    value = value if isinstance(value, dict) else {}
    fallback = inherited if isinstance(inherited, dict) else {}
    size = value.get("size_px", fallback.get("size_px", 5))
    shape = value.get("shape", fallback.get("shape", "circle"))
    visible = value.get("visible", True)
    return {
        "size_px": max(1, min(24, size)) if type(size) is int else 5,
        "shape": shape if shape in ("circle", "square", "diamond") else "circle",
        "visible": visible if type(visible) is bool else True,
    }


def tool_button(parent, glyph, caption, *, width=26):
    button = QToolButton(parent, objectName="previewTool")
    button.setFixedSize(width, 26)
    button.hide()
    if glyph:
        button.setIcon(icon(glyph, 16))
    if caption:
        button.setToolTip(tr(caption))
        button.setAccessibleName(tr(caption))
    return button


def menu_button(parent, menu, glyph=None, caption=None, *, width=30):
    button = tool_button(parent, glyph, caption, width=width)
    button.setMenu(menu)
    button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    return button


class ViewportTools(QFrame):
    """Keep viewport controls inside their own canvas, including narrow panes."""

    def __init__(self, parent):
        super().__init__(parent, objectName="previewTools")
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(3, 3, 3, 3)
        self._grid.setSpacing(3)
        self._placement = None
        self._tight = False

    def arrange(self, buttons, readout=None, *, compact_buttons=None):
        parent = self.parentWidget()
        tight = parent.width() < 84
        if tight != self._tight:
            self._tight = tight
            padding = 1 if tight else 3
            self._grid.setContentsMargins(padding, padding, padding, padding)
            self._grid.setSpacing(2 if tight else 3)
        margins = self._grid.contentsMargins()
        spacing = self._grid.horizontalSpacing()
        inset = 10 if parent.width() >= 120 else 2
        available = parent.width() - 2 * inset - margins.left() - margins.right() - 2 * self.frameWidth()
        widths = tuple(button.width() for button in buttons)
        if compact_buttons is not None and sum(widths) + (len(widths) - 1) * spacing > available:
            buttons = compact_buttons
            widths = tuple(button.width() for button in buttons)
        columns = len(buttons)
        while columns > 1 and sum(max(widths[i::columns]) for i in range(columns)) + (columns - 1) * spacing > available:
            columns -= 1
        if len(buttons) == 4 and columns == 3:
            columns = 2
        last_row = len(buttons) % columns if columns < len(buttons) else len(buttons)
        show_readout = False
        if readout is not None and last_row:
            used_width = sum(max(widths[i::columns]) for i in range(columns)) + (columns - 1) * spacing
            reserve = readout.minimumWidth() + spacing
            if last_row < columns:
                reserve = max(0, readout.minimumWidth() - max(widths[last_row::columns]))
            show_readout = used_width + reserve <= available
        placement = tuple(buttons), columns, bool(show_readout)
        if placement != self._placement:
            old_buttons = self._placement[0] if self._placement else ()
            self._placement = placement
            for old in old_buttons:
                self._grid.removeWidget(old)
                if old not in buttons:
                    old.hide()
            for index, button in enumerate(buttons):
                self._grid.addWidget(button, index // columns, index % columns)
                button.show()
            if readout is not None:
                self._grid.removeWidget(readout)
                if show_readout:
                    self._grid.addWidget(readout, (len(buttons) - 1) // columns, last_row)
                readout.setVisible(bool(show_readout))
        self.adjustSize()
        top = min(inset, max(2, parent.height() - self.height() - 2))
        self.move(max(0, parent.width() - self.width() - inset), top)
        self.raise_()


class NavigationMenu(QMenu):
    def __init__(self, toolbar, controls, caption):
        super().__init__(toolbar)
        self._caption = caption
        self._controls = controls
        self._items = []
        for control in controls:
            action = self.addAction(control.toolTip())
            if control.isCheckable():
                action.setCheckable(True)
                action.setChecked(control.isChecked())
                action.toggled.connect(control.setChecked)
                control.toggled.connect(action.setChecked)
            else:
                action.triggered.connect(control.click)
            self._items.append(action)
        self.button = menu_button(toolbar, self, "hand", caption, width=26)
        self.aboutToShow.connect(self.refresh_appearance)
        self.refresh_appearance()

    def refresh_appearance(self):
        self.button.setIcon(icon("hand", 16))
        self.button.setToolTip(tr(self._caption))
        self.button.setAccessibleName(self.button.toolTip())
        for control, action in zip(self._controls, self._items):
            action.setText(control.toolTip())
            action.setIcon(control.icon())
            action.setEnabled(control.isEnabled())


class ElidingLabel(QLabel):
    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def clear(self):
        self.setText("")

    def paintEvent(self, event):
        painter = QPainter(self)
        bounds = self.contentsRect()
        text = painter.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, bounds.width())
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(bounds, self.alignment(), text)


class DisplayMenu(QMenu):
    changed = Signal(str)

    def __init__(self, choices, parent, *, title="Отображение вьюпорта"):
        super().__init__(parent)
        self._choices = choices
        self._title = title
        self._mode = choices[0][1]
        self._buttons = []
        self._group = QActionGroup(self)
        self._actions = {}
        for caption, mode, _glyph in choices:
            action = self.addAction(tr(caption))
            action.setData(mode)
            action.setCheckable(True)
            self._group.addAction(action)
            action.triggered.connect(lambda _checked, value=mode: self.changed.emit(value))
            self._actions[mode] = action
        self.refresh_appearance()

    def button(self, parent, *, glyph=None):
        button = menu_button(parent, self)
        self._buttons.append((button, glyph))
        self.refresh_appearance()
        return button

    def set_mode(self, mode):
        if mode in self._actions and mode != self._mode:
            self._mode = mode
            self.refresh_appearance()

    def set_available(self, mode, available):
        self._actions[mode].setEnabled(available)

    def set_visible(self, mode, visible):
        self._actions[mode].setVisible(visible)

    def refresh_appearance(self):
        title = tr(self._title)
        self.setTitle(title)
        for caption, mode, glyph in self._choices:
            action = self._actions[mode]
            action.setText(tr(caption))
            action.setIcon(icon(glyph, 16))
            action.setChecked(mode == self._mode)
        current = self._actions[self._mode]
        for button, glyph in self._buttons:
            button.setIcon(icon(glyph, 16) if glyph else current.icon())
            button.setToolTip(f"{title} · {current.text()}")
            button.setAccessibleName(title)


class PointDisplayMenu(QMenu):
    changed = Signal(object)

    def __init__(self, caption, visibility, parent):
        super().__init__(parent)
        self._caption, self._visibility = caption, visibility
        self.visible_action = self.addAction(tr(visibility))
        self.visible_action.setCheckable(True)
        self.visible_action.setChecked(True)
        panel = QWidget(self)
        form = QFormLayout(panel)
        form.setContentsMargins(10, 4, 10, 6)
        self.size_caption, self.shape_caption = QLabel(), QLabel()
        self.size = QSpinBox(panel)
        self.size.setRange(1, 24)
        self.size.setValue(5)
        self.size.setSuffix(" px")
        self.size.setKeyboardTracking(False)
        self.shape = QComboBox(panel)
        for label, key in SHAPES:
            self.shape.addItem(tr(label), key)
        form.addRow(self.size_caption, self.size)
        form.addRow(self.shape_caption, self.shape)
        settings = QWidgetAction(self)
        settings.setDefaultWidget(panel)
        self.addAction(settings)
        self.visible_action.toggled.connect(self._publish)
        self.size.valueChanged.connect(self._publish)
        self.shape.currentIndexChanged.connect(self._publish)
        self.refresh_language()

    def style_values(self):
        return {"size_px": self.size.value(), "shape": self.shape.currentData(),
                "visible": self.visible_action.isChecked()}

    def set_style(self, value):
        value = point_display_style(value)
        with QSignalBlocker(self.visible_action), QSignalBlocker(self.size), QSignalBlocker(self.shape):
            self.visible_action.setChecked(value["visible"])
            self.size.setValue(value["size_px"])
            self.shape.setCurrentIndex(self.shape.findData(value["shape"]))

    def refresh_language(self):
        self.setTitle(tr(self._caption))
        self.visible_action.setText(tr(self._visibility))
        self.size_caption.setText(tr("Диаметр точек"))
        self.shape_caption.setText(tr("Форма точек"))
        self.size.setAccessibleName(self.size_caption.text())
        self.shape.setAccessibleName(self.shape_caption.text())
        for index, (label, _key) in enumerate(SHAPES):
            self.shape.setItemText(index, tr(label))

    def _publish(self, _value):
        self.changed.emit(self.style_values())


class CenteredPlayback(QWidget):
    """Keep transport centered, with a separate caption row when space is tight."""

    def __init__(self, parent, buttons, caption):
        super().__init__(parent)
        self.controls = QWidget(self)
        row = QHBoxLayout(self.controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        for button in buttons:
            row.addWidget(button)
        self.caption = caption
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(0)
        self.grid.setVerticalSpacing(4)
        self.grid.addWidget(self.controls, 0, 1, Qt.AlignmentFlag.AlignHCenter)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(2, 1)
        self._placement = None
        self._place_caption()

    def _place_caption(self):
        caption_width = self.caption.sizeHint().width()
        side = caption_width + 4
        compact = self.width() < self.controls.sizeHint().width() + 2 * side
        placement = compact, 0 if compact else side
        if placement == self._placement:
            return
        self._placement = placement
        self.grid.removeWidget(self.caption)
        if compact:
            self.grid.addWidget(self.caption, 1, 0, 1, 3, Qt.AlignmentFlag.AlignRight)
        else:
            self.grid.addWidget(self.caption, 0, 2, Qt.AlignmentFlag.AlignRight)
        self.grid.setColumnMinimumWidth(0, placement[1])
        self.grid.setColumnMinimumWidth(2, placement[1])

    def event(self, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest) and hasattr(self, "_placement"):
            self._place_caption()
        return super().event(event)
