"""Draft state and inline controls for planar corners in the shot viewport."""

from math import isnan

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from .i18n import tr
from .planar_tracking import valid_quad


_EMPTY = (None, None, None, None)
_CORNER_LABELS = ("верхний левый", "верхний правый", "нижний правый", "нижний левый")


class PlanarDraft:
    """Hold uncommitted corners and one undo item per completed drag."""

    def __init__(self, node_id, index, corners):
        self.node_id = node_id
        self.index = index
        self.corners = tuple(None if point is None else tuple(map(float, point)) for point in corners)
        if len(self.corners) != len(_EMPTY):
            raise ValueError("A planar draft needs four corner slots.")
        self.armed = next((i for i, point in enumerate(self.corners) if point is None), None)
        self._history = []
        self._drag = None

    @property
    def valid(self):
        return None not in self.corners and valid_quad(np.float32(self.corners) / 100.)

    @property
    def can_undo(self):
        return bool(self._history) or (self._drag is not None and self.corners != self._drag[1][0])

    def _snapshot(self):
        return self.corners, self.armed

    def _finish_drag(self):
        if self._drag is not None:
            _, previous = self._drag
            self._drag = None
            if self.corners != previous[0]:
                self._history.append(previous)

    def set_corner(self, index, x, y, *, finished=True):
        if not 0 <= index < len(self.corners):
            raise IndexError(index)
        x, y = float(x), float(y)
        if isnan(x) or isnan(y):
            return
        point = tuple(round(min(100., max(0., value)), 2) for value in (x, y))
        if self._drag is not None and self._drag[0] != index:
            self._finish_drag()
        if self._drag is None:
            self._drag = index, self._snapshot()
        self.corners = (*self.corners[:index], point, *self.corners[index + 1:])
        if finished:
            self._finish_drag()
            self.armed = None
        else:
            self.armed = index

    def undo(self):
        if self._drag is not None:
            _, previous = self._drag
            self._drag = None
            if self.corners != previous[0]:
                self.corners, self.armed = previous
                return
        if self._history:
            self.corners, self.armed = self._history.pop()

    def clear(self):
        self._finish_drag()
        if self.corners != _EMPTY:
            self._history.append(self._snapshot())
        self.corners, self.armed = _EMPTY, 0


class PlanarEditTools(QWidget):
    apply_requested = Signal()
    cancel_requested = Signal()
    undo_requested = Signal()
    clear_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 4, 8, 4)
        row.setSpacing(6)
        self.status = QLabel(objectName="muted")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row.addWidget(self.status, 1)
        self.undo = QPushButton(objectName="transport", autoDefault=False)
        self.clear = QPushButton(objectName="transport", autoDefault=False)
        self.cancel = QPushButton(objectName="transport", autoDefault=False)
        self.apply = QPushButton(objectName="primary", autoDefault=False)
        for button, signal in ((self.undo, self.undo_requested), (self.clear, self.clear_requested),
                               (self.cancel, self.cancel_requested), (self.apply, self.apply_requested)):
            button.clicked.connect(signal)
            row.addWidget(button)
        self.hide()

    def show_draft(self, draft):
        self.setVisible(draft is not None)
        if draft is None:
            return
        self.undo.setText(tr("Отменить правку"))
        self.clear.setText(tr("Очистить"))
        self.cancel.setText(tr("Отмена"))
        self.apply.setText(tr("Применить углы"))
        self.undo.setEnabled(draft.can_undo)
        self.clear.setEnabled(any(point is not None for point in draft.corners))
        self.apply.setEnabled(draft.valid)

        missing = next((index for index, point in enumerate(draft.corners) if point is None), None)
        active = draft.armed if draft.armed is not None else missing
        if active is not None:
            hint = tr("Укажите угол {0} · {1}", active + 1, tr(_CORNER_LABELS[active]))
        elif draft.valid:
            hint = tr("Перетащите углы рамки.")
        else:
            hint = tr("Проверьте порядок углов и площадь контура.")
        frame = tr("Углы плоскости · кадр {0}", draft.index + 1)
        self.status.setText(hint)
        self.status.setToolTip(f"{frame}\n{hint}")
        self.setAccessibleName(frame)
