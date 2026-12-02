import math

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from .alignment import AXES
from .alignment_panel import UNIT_LABELS
from .i18n import tr
from .scene_cubes import SHAPE_LABELS

PIVOTS = {
    "Центр": (0., 0., 0.), "Основание": (0., 0., -.5), "Верх": (0., 0., .5),
}


class CoordinateSpin(QDoubleSpinBox):
    def textFromValue(self, value):
        # Each XYZ value shares a narrow row in the scene inspector.
        locale = self.locale()
        text = super().textFromValue(value)
        if locale.decimalPoint() in text:
            text = text.rstrip("0").rstrip(locale.decimalPoint())
        return text


class CubePanel(QWidget):
    add_requested = Signal()
    pick_requested = Signal(bool)
    remove_requested = Signal()
    selected = Signal(object)
    edited = Signal(str, int, float)
    pivot_changed = Signal(object)

    def __init__(self):
        super().__init__()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(QLabel("Примитивы", objectName="metric"))
        self.shape = QComboBox()
        self.shape.setAccessibleName("Тип примитива")
        for kind, source in SHAPE_LABELS.items():
            self.shape.addItem(source.replace(" {0}", ""), kind)
        column.addWidget(self.shape)
        actions = QHBoxLayout()
        self.add = QPushButton("Добавить примитив")
        self.add.setToolTip("Добавить примитив в начало сцены или в центр видимого облака.")
        self.pick = QPushButton("По трек-точке")
        self.pick.setToolTip("Выберите точку в кадре, чтобы задать начальную позицию примитива.")
        self.pick.setCheckable(True)
        actions.addWidget(self.add)
        actions.addWidget(self.pick)
        column.addLayout(actions)
        self.editor = QWidget()
        edit_layout = QVBoxLayout(self.editor)
        edit_layout.setContentsMargins(0, 0, 0, 0)
        selection = QHBoxLayout()
        self.objects = QComboBox()
        self.objects.setAccessibleName("Выбранный примитив")
        self.remove = QPushButton("Удалить")
        self.remove.setToolTip("Удалить выбранный примитив")
        selection.addWidget(self.objects, 1)
        selection.addWidget(self.remove)
        edit_layout.addLayout(selection)
        self.fields = QWidget()
        grid = QGridLayout(self.fields)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(3)
        for row, axis in enumerate(AXES, 1):
            grid.addWidget(QLabel(axis), row, 0)
        self.labels, self.spins = [], []
        for col, kind in enumerate(("center", "rotation_deg", "dimensions"), 1):
            label = QLabel()
            grid.addWidget(label, 0, col)
            grid.setColumnStretch(col, 1)
            self.labels.append(label)
            controls = []
            for i, axis in enumerate(AXES):
                spin = CoordinateSpin(decimals=9, minimum=-1e12, maximum=1e12)
                if kind == "rotation_deg":
                    spin.setDecimals(2)
                    spin.setRange(-180., 180.)
                    spin.setWrapping(True)
                    spin.setSingleStep(1.)
                elif kind == "dimensions":
                    spin.setMinimum(1e-9)
                spin.setKeyboardTracking(False)
                spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
                spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                spin.setMinimumWidth(51)
                grid.addWidget(spin, i + 1, col)
                spin.valueChanged.connect(lambda value, field=kind, axis_index=i: self.edited.emit(field, axis_index, value))
                controls.append(spin)
            self.spins.append(controls)
        edit_layout.addWidget(self.fields)
        self.pivot = QWidget()
        pivot_layout = QVBoxLayout(self.pivot)
        pivot_layout.setContentsMargins(0, 0, 0, 0)
        self.pivot_mode = QComboBox()
        self.pivot_mode.setAccessibleName("Локальная нулевая точка")
        for name, values in PIVOTS.items():
            self.pivot_mode.addItem(name, values)
        self.pivot_mode.addItem("Свои координаты", None)
        pivot_layout.addWidget(QLabel("Локальная нулевая точка"))
        pivot_layout.addWidget(self.pivot_mode)
        self.pivot_fields = QWidget()
        pivot_xyz = QHBoxLayout(self.pivot_fields)
        pivot_xyz.setContentsMargins(0, 0, 0, 0)
        pivot_xyz.setSpacing(3)
        self.offsets = []
        for axis in AXES:
            spin = CoordinateSpin(decimals=3, minimum=-1000., maximum=1000., suffix=" %", keyboardTracking=False)
            spin.setAccessibleName(axis)
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            spin.setMinimumWidth(48)
            spin.valueChanged.connect(self._pivot_offsets)
            self.offsets.append(spin)
            pivot_xyz.addWidget(QLabel(axis))
            pivot_xyz.addWidget(spin, 1)
        pivot_layout.addWidget(self.pivot_fields)
        self.pivot_mode.currentIndexChanged.connect(self._pivot_mode)
        edit_layout.addWidget(self.pivot)
        self.hint = QLabel("Потяните за цветную ось нулевой точки, чтобы переместить примитив.", wordWrap=True)
        self.hint.setObjectName("muted")
        edit_layout.addWidget(self.hint)
        column.addWidget(self.editor)
        self.add.clicked.connect(self.add_requested)
        self.pick.toggled.connect(self.pick_requested)
        self.remove.clicked.connect(self.remove_requested)
        self.objects.currentIndexChanged.connect(lambda _: self.selected.emit(self.objects.currentData()))

    def _pivot_mode(self):
        values = self.pivot_mode.currentData()
        self.pivot_fields.setVisible(values is None)
        if values is not None:
            self.pivot_changed.emit(tuple(values))

    def _pivot_offsets(self):
        self.pivot_changed.emit(tuple(spin.value() / 100 for spin in self.offsets))

    def show_cubes(self, cubes, selected, alignment):
        unit = tr(UNIT_LABELS[alignment.unit]) if alignment and alignment.unit else tr("ед.")
        self.editor.setVisible(bool(cubes))
        with QSignalBlocker(self.objects):
            self.objects.clear()
            self.objects.addItem(tr("Без выделения"), None)
            for cube in cubes:
                self.objects.addItem(tr(SHAPE_LABELS[cube.kind], cube.id), cube.id)
            self.objects.setCurrentIndex(self.objects.findData(selected))
        cube = next((item for item in cubes if item.id == selected), None)
        self.remove.setEnabled(cube is not None)
        self.fields.setVisible(cube is not None)
        self.pivot.setVisible(cube is not None)
        if cube is None:
            return
        for index in (1, 2):
            self.pivot_mode.model().item(index).setEnabled(cube.kind != "plane")
        with QSignalBlocker(self.pivot_mode):
            preset = list(PIVOTS.values())
            if cube.pivot in preset and (self.pivot_mode.currentData() is not None
                                         or getattr(self, "_pivot_object", None) != cube.id):
                self.pivot_mode.setCurrentIndex(preset.index(cube.pivot))
            else:
                self.pivot_mode.setCurrentIndex(self.pivot_mode.count() - 1)
        self._pivot_object = cube.id
        self.pivot_fields.setVisible(self.pivot_mode.currentData() is None)
        for spin, value in zip(self.offsets, cube.pivot):
            with QSignalBlocker(spin):
                spin.setValue(value * 100)
        values_by_row = cube.display_transform(alignment)
        step = 10 ** math.floor(math.log10(max(values_by_row[2]) * .1))
        for name, label, spins, values in zip(("Позиция", "Поворот", "Размер"), self.labels, self.spins, values_by_row):
            label.setText(f"{tr(name)}, {'°' if name == 'Поворот' else unit}")
            for axis, spin, value in zip(AXES, spins, values):
                spin.setAccessibleName(f"{tr(name)} {axis}")
                spin.setToolTip(f"{tr(name)} {axis} · {spin.textFromValue(float(value))}")
                with QSignalBlocker(spin):
                    if name != "Поворот":
                        spin.setSingleStep(step)
                    spin.setValue(float(value))
