from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget,
)

from .alignment import AXES, METERS_PER_UNIT
from .i18n import render_text, tr


ROLE_LABELS = {"origin": "Начало O", "x": "Направление +X", "y": "Сторона +Y",
               "a": "Точка A", "b": "Точка B", "axis_start": "От точки", "axis_end": "К точке",
               "second_start": "От второй точки", "second_end": "Ко второй точке"}
ROLE_MARKS = {"origin": "O", "x": "X", "y": "Y", "a": "A", "b": "B",
              "axis_start": "1a", "axis_end": "1b", "second_start": "2a", "second_end": "2b"}
UNIT_LABELS = {"mm": "мм", "cm": "см", "m": "м"}


class AlignmentPanel(QWidget):
    pick_changed = Signal()
    apply_requested = Signal()
    reset_requested = Signal()
    rotation_changed = Signal()

    def __init__(self):
        super().__init__()
        self.picks = {}
        self.coordinates = {}
        self.tracks = {}
        self.active_role = None
        self.saved = None
        self.issue = None
        self.last_unit = "m"
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        heading = QLabel("Координаты сцены", objectName="metric")
        column.addWidget(heading)
        hint = QLabel("Выбирайте трек-точки на неподвижных деталях. O задаёт начало. "
                      "В режиме пар направление оси идёт от первой точки ко второй, независимо от O.", wordWrap=True)
        column.addWidget(hint)
        form = QFormLayout()
        column.addLayout(form)
        self.pick_buttons, self.clear_buttons = {}, {}
        self._add_pick(form, "origin")
        self.axis_mode = QComboBox()
        self.axis_mode.addItem("От начала O", "origin")
        self.axis_mode.addItem("По парам точек", "pairs")
        form.addRow("Ориентация", self.axis_mode)
        self.legacy_fields = QWidget()
        legacy = QFormLayout(self.legacy_fields)
        legacy.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.legacy_fields)
        for role in ("x", "y"):
            self._add_pick(legacy, role)
        self.pair_fields = QWidget()
        pair_form = QFormLayout(self.pair_fields)
        pair_form.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.pair_fields)
        self.primary_axis, self.secondary_axis = QComboBox(), QComboBox()
        self.secondary_axis.addItem("Не задана", None)
        for axis in AXES:
            self.primary_axis.addItem("+" + axis, axis)
            self.secondary_axis.addItem("+" + axis, axis)
        pair_form.addRow("Первая ось", self.primary_axis)
        for role in ("axis_start", "axis_end"):
            self._add_pick(pair_form, role)
        pair_form.addRow("Вторая ось", self.secondary_axis)
        self.second_fields = QWidget()
        second_form = QFormLayout(self.second_fields)
        second_form.setContentsMargins(0, 0, 0, 0)
        pair_form.addRow(self.second_fields)
        for role in ("second_start", "second_end"):
            self._add_pick(second_form, role)
        form = QFormLayout()
        column.addLayout(form)
        self.angles = []
        angles_row = QHBoxLayout()
        angles_row.setSpacing(3)
        column.addWidget(QLabel("Доворот осей", objectName="section"))
        column.addLayout(angles_row)
        for axis in AXES:
            spin = QDoubleSpinBox(decimals=2, minimum=-180., maximum=180., singleStep=.5)
            spin.setWrapping(True)
            spin.setSuffix("°")
            spin.setKeyboardTracking(False)
            spin.setAccessibleName(axis + " (°)")
            spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            spin.setMinimumWidth(53)
            angles_row.addWidget(QLabel(axis))
            angles_row.addWidget(spin, 1)
            self.angles.append(spin)
            spin.valueChanged.connect(lambda _: self.rotation_changed.emit())
        self.zero_angles = QPushButton("Обнулить углы")
        self.zero_angles.clicked.connect(self._zero_rotation)
        column.addWidget(self.zero_angles)

        self.measure = QComboBox()
        for text, value in (("Без привязки", "none"), ("От O до точки X", "origin_x"), ("Между A и B", "custom")):
            self.measure.addItem(text, value)
        self.measure.addItem("По первой паре оси", "axis_pair")
        form.addRow("Масштаб", self.measure)
        self.segment_fields = QWidget()
        segment = QFormLayout(self.segment_fields)
        segment.setContentsMargins(0, 0, 0, 0)
        for role in ("a", "b"):
            self._add_pick(segment, role)
        column.addWidget(self.segment_fields)
        self.distance_fields = QWidget()
        distance_row = QFormLayout(self.distance_fields)
        distance_row.setContentsMargins(0, 0, 0, 0)
        entry = QHBoxLayout()
        self.distance = QDoubleSpinBox()
        self._distance_range("m")
        self.distance.setValue(1.)
        self.distance.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.distance.setMinimumWidth(80)
        self.distance.setKeyboardTracking(False)
        self.unit = QComboBox()
        for value, name in UNIT_LABELS.items():
            self.unit.addItem(name, value)
        self.unit.setCurrentIndex(self.unit.findData("m"))
        entry.addWidget(self.distance, 1)
        entry.addWidget(self.unit)
        distance_row.addRow("Расстояние", entry)
        column.addWidget(self.distance_fields)
        self.apply_button = QPushButton("Применить привязку", objectName="primary")
        self.reset_button = QPushButton("Сбросить привязку")
        column.addWidget(self.apply_button)
        column.addWidget(self.reset_button)
        self.note = QLabel(wordWrap=True, objectName="muted")
        column.addWidget(self.note)
        self.measure.currentIndexChanged.connect(self._measure_changed)
        self.axis_mode.currentIndexChanged.connect(self._axes_changed)
        self.primary_axis.currentIndexChanged.connect(self._axes_changed)
        self.secondary_axis.currentIndexChanged.connect(self._axes_changed)
        self.unit.currentIndexChanged.connect(self._unit_changed)
        self.distance.valueChanged.connect(self._edited)
        self.apply_button.clicked.connect(self.apply_requested)
        self.reset_button.clicked.connect(self.reset_requested)
        self.refresh_text()

    def _add_pick(self, form, role):
        row = QHBoxLayout()
        pick = QPushButton()
        pick.setCheckable(True)
        pick.setAccessibleName(ROLE_LABELS[role])
        pick.clicked.connect(lambda _: self.pick(None if self.active_role == role else role))
        clear = QPushButton("×")
        clear.setFixedWidth(30)
        clear.setToolTip("Убрать точку")
        clear.clicked.connect(lambda _: self.clear_role(role))
        self.pick_buttons[role], self.clear_buttons[role] = pick, clear
        row.addWidget(pick, 1)
        numeric = QPushButton("XYZ")
        numeric.setFixedWidth(43)
        numeric.setToolTip("Ввести координаты точки вручную")
        numeric.clicked.connect(lambda _: self._enter_coordinates(role))
        row.addWidget(numeric)
        row.addWidget(clear)
        form.addRow(ROLE_LABELS[role], row)

    def pick(self, role):
        self.active_role = role
        self.issue = None
        self.refresh_text()
        self.pick_changed.emit()

    def clear_role(self, role):
        self.picks.pop(role, None)
        self.coordinates.pop(role, None)
        self.pick(None)

    def accept_point(self, point_id):
        if self.active_role:
            self.picks[self.active_role] = point_id
            self.coordinates.pop(self.active_role, None)
            self.pick(None)

    def _enter_coordinates(self, role):
        dialog = QDialog(self)
        dialog.setWindowTitle(tr(ROLE_LABELS[role]))
        form = QFormLayout(dialog)
        form.addRow(QLabel(tr("Координаты в исходной системе трекинга"), wordWrap=True))
        track = self.tracks.get(self.picks.get(role), {})
        values = self.coordinates.get(role, track.get("xyz", (0., 0., 0.)))
        inputs = []
        for axis, value in zip(AXES, values):
            control = QDoubleSpinBox(decimals=8, minimum=-1e12, maximum=1e12)
            control.setValue(value)
            form.addRow(axis, control)
            inputs.append(control)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(dialog.accept)
        actions.rejected.connect(dialog.reject)
        form.addRow(actions)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.picks.pop(role, None)
            self.coordinates[role] = [control.value() for control in inputs]
            self.pick(None)
        dialog.deleteLater()

    def draft(self):
        mode = self.measure.currentData()
        pairs = self.axis_mode.currentData() == "pairs"
        roles = {"origin", "x", "y"} if not pairs else {"origin", "axis_start", "axis_end"}
        data = {}
        if pairs:
            data["primary_axis"] = self.primary_axis.currentData()
            if self.secondary_axis.currentData():
                data["secondary_axis"] = self.secondary_axis.currentData()
                roles.update(("second_start", "second_end"))
        if mode == "custom":
            roles.update(("a", "b"))
        data.update(picks={k: v for k, v in self.picks.items() if k in roles}, scale_mode=mode,
                    unit=self.unit.currentData(), distance=self.distance.value())
        manual = {role: xyz for role, xyz in self.coordinates.items() if role in roles}
        if manual:
            data["coordinates"] = manual
        if any(self.rotation()):
            data["rotation_deg"] = self.rotation()
        return data

    def rotation(self):
        return [spin.value() for spin in self.angles]

    def set_rotation(self, degrees):
        for spin, value in zip(self.angles, degrees):
            with QSignalBlocker(spin):
                spin.setValue(value)

    def _zero_rotation(self):
        self.set_rotation((0, 0, 0))
        self.rotation_changed.emit()

    def load(self, settings):
        self.saved = settings
        source = settings or {}
        self.picks = dict(source.get("picks", {}))
        self.coordinates = dict(source.get("coordinates", {}))
        self.last_unit = source.get("unit", "m")
        with QSignalBlocker(self.axis_mode), QSignalBlocker(self.primary_axis), QSignalBlocker(self.secondary_axis):
            self.axis_mode.setCurrentIndex(int("primary_axis" in source))
            self.primary_axis.setCurrentIndex(max(0, self.primary_axis.findData(source.get("primary_axis", "X"))))
            self.secondary_axis.setCurrentIndex(max(0, self.secondary_axis.findData(source.get("secondary_axis"))))
        self.set_rotation(source.get("rotation_deg", (0, 0, 0)))
        with QSignalBlocker(self.measure), QSignalBlocker(self.unit), QSignalBlocker(self.distance):
            self.measure.setCurrentIndex(max(0, self.measure.findData(source.get("scale_mode", "none"))))
            self.unit.setCurrentIndex(self.unit.findData(self.last_unit))
            self._distance_range(self.last_unit)
            self.distance.setValue(source.get("distance", 1.))
        self.pick(None)

    def _measure_changed(self):
        self.pick(None)

    def _axes_changed(self):
        pairs = self.axis_mode.currentData() == "pairs"
        if self.primary_axis.currentData() == self.secondary_axis.currentData():
            with QSignalBlocker(self.secondary_axis):
                self.secondary_axis.setCurrentIndex(0)
        mode = self.measure.currentData()
        if mode in ("origin_x", "axis_pair"):
            with QSignalBlocker(self.measure):
                self.measure.setCurrentIndex(self.measure.findData("axis_pair" if pairs else "origin_x"))
        self.pick(None)

    def _unit_changed(self):
        unit = self.unit.currentData()
        value = self.distance.value() * METERS_PER_UNIT[self.last_unit] / METERS_PER_UNIT[unit]
        self.last_unit = unit
        with QSignalBlocker(self.distance):
            self._distance_range(unit)
            self.distance.setValue(value)
        self._edited()

    def _distance_range(self, unit):
        self.distance.setDecimals({"m": 9, "cm": 7, "mm": 6}[unit])
        self.distance.setRange(1e-9 / METERS_PER_UNIT[unit], 1e9 / METERS_PER_UNIT[unit])

    def _edited(self):
        self.issue = None
        self.refresh_text()

    def refresh_text(self):
        mode = self.measure.currentData()
        pairs = self.axis_mode.currentData() == "pairs"
        self.legacy_fields.setVisible(not pairs)
        self.pair_fields.setVisible(pairs)
        self.second_fields.setVisible(self.secondary_axis.currentData() is not None)
        self.measure.model().item(self.measure.findData("origin_x")).setEnabled(not pairs)
        self.measure.model().item(self.measure.findData("axis_pair")).setEnabled(pairs)
        for i in range(1, self.secondary_axis.count()):
            self.secondary_axis.model().item(i).setEnabled(self.secondary_axis.itemData(i) != self.primary_axis.currentData())
        self.zero_angles.setEnabled(any(self.rotation()))
        self.segment_fields.setVisible(mode == "custom")
        self.distance_fields.setVisible(mode != "none")
        for role, button in self.pick_buttons.items():
            point_id = self.picks.get(role)
            manual = self.coordinates.get(role)
            button.setChecked(role == self.active_role)
            caption = tr("Задана") if manual is not None else tr("Выбрать")
            if point_id is not None:
                caption = f"#{point_id}"
            if role == self.active_role:
                caption = tr("На кадре…")
            button.setText(caption)
            button.setToolTip(tr("{0:g} / {1:g} / {2:g}", *manual) if manual is not None else "")
            self.clear_buttons[role].setEnabled(point_id is not None or manual is not None)
        has_points = bool(self.picks or self.coordinates)
        self.apply_button.setEnabled(has_points)
        self.reset_button.setEnabled(self.saved is not None or has_points)
        if self.issue:
            caption = render_text(self.issue)
        elif self.active_role:
            caption = tr("Щёлкните по трек-точке на кадре для «{0}».", tr(ROLE_LABELS[self.active_role]))
        elif self.saved and self.draft() == self.saved:
            caption = tr("Привязка применена к этому решению камеры.")
        elif has_points:
            caption = tr("Нажмите «Применить привязку», чтобы обновить сцену и экспорт.")
        else:
            caption = tr("Исходная система координат трекинга.")
        self.note.setText(caption)
