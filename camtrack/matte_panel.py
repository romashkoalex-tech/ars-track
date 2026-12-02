"""Controls for object prompts, matte tuning, and export."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)


def _combo(items):
    control = QComboBox()
    control.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    control.setMinimumContentsLength(6)
    for label, value in items:
        control.addItem(label, value)
    return control


def _spin(minimum, maximum, value=0, suffix=" px", *, fractional=False):
    control = QDoubleSpinBox() if fractional else QSpinBox()
    if fractional:
        control.setDecimals(2)
        control.setSingleStep(.25)
    control.setRange(minimum, maximum)
    control.setSuffix(suffix)
    control.setValue(value)
    control.setKeyboardTracking(False)
    return control


def _form():
    form = QFormLayout()
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setVerticalSpacing(6)
    return form


def _pair(first, second):
    row = QHBoxLayout()
    row.setSpacing(6)
    row.addWidget(first, 1)
    row.addWidget(second, 1)
    return row


class MattePanel(QWidget):
    def __init__(self):
        super().__init__()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)
        title = QLabel("Матте объектов", objectName="metric")
        column.addWidget(title)
        self.objects = _combo(())
        self.objects.setAccessibleName("Объект матте")
        column.addWidget(self.objects)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.add = QPushButton("Добавить")
        self.rename = QPushButton("Имя")
        self.rename.setToolTip("Переименовать")
        self.rename.setAccessibleName("Переименовать")
        self.remove = QPushButton("Удалить")
        for item in (self.add, self.rename, self.remove):
            row.addWidget(item)
        column.addLayout(row)

        self.tuning_tabs = QTabWidget(objectName="matteModes")
        self.segmentation_page = self._segmentation()
        self.tuning_page = self._tuning()
        self.tuning_tabs.addTab(self.segmentation_page, "Выделение")
        self.tuning_tabs.addTab(self.tuning_page, "Доводка")
        column.addWidget(self.tuning_tabs)

        self.info = QLabel("", objectName="muted")
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setWordWrap(True)
        column.addWidget(self.info)
        self.export = QPushButton("Экспорт PNG")
        self.export.setToolTip("Экспорт PNG по исходнику")
        self.export.setAccessibleName("Экспорт PNG по исходнику")
        column.addWidget(self.export)
        column.addStretch(1)

    def _segmentation(self):
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 9, 0, 0)
        column.setSpacing(8)
        self.prompt_tool = _combo((("Точки", "points"), ("Штрих", "stroke"), ("Кисть", "brush")))
        self.prompt_tool.setAccessibleName("Инструмент выделения")
        self.prompt_radius = _spin(1, 256, 24)
        self.prompt_radius.setToolTip("Радиус кисти в исходных пикселях")
        self.prompt_form = _form()
        self.prompt_form.addRow("Инструмент", self.prompt_tool)
        self.prompt_form.addRow("Радиус кисти", self.prompt_radius)
        self.prompt_form.setRowVisible(self.prompt_radius, False)
        column.addLayout(self.prompt_form)
        self.pick = QPushButton("Разметить кадр", checkable=True)
        self.pick.setToolTip("Нанести подсказки на кадре")
        self.pick.setAccessibleName("Нанести подсказки на кадре")
        column.addWidget(self.pick)
        prompt = QLabel("ЛКМ — объект (+), ПКМ — фон (−).", objectName="muted")
        prompt.setWordWrap(True)
        column.addWidget(prompt)
        self.add_region = QPushButton("Добавить область")
        self.add_region.setToolTip("Сохранить готовое матте и разметить ещё одну область.")
        self.cancel_region = QPushButton("Отменить добавление")
        self.add_region.hide()
        self.cancel_region.hide()
        column.addWidget(self.add_region)
        column.addWidget(self.cancel_region)
        self.clear = QPushButton("Очистить подсказки кадра")
        self.preview = QPushButton("Превью кадра")
        column.addWidget(self.clear)
        column.addWidget(self.preview)
        self.refine = QCheckBox("Уточнять край по RGB")
        self.refine.setToolTip("PyMatting уточняет альфу на границе контура в разрешении исходника.")
        column.addWidget(self.refine)
        self.edge_width = _spin(0, 160)
        self.edge_width.setSpecialValueText("Авто")
        self.edge_width.setToolTip("Ширина полосы уточнения по обе стороны контура в пикселях исходника.")
        form = _form()
        form.addRow("Полоса уточнения", self.edge_width)
        column.addLayout(form)
        self.propagate = QPushButton("Рассчитать матте", objectName="primary")
        self.propagate.setToolTip("Рассчитать матте по диапазону")
        self.propagate.setAccessibleName("Рассчитать матте по диапазону")
        column.addWidget(self.propagate)
        column.addStretch(1)
        return page

    def _tuning(self):
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 9, 0, 0)
        column.setSpacing(8)
        self.preview_mode = _combo((("Наложение", "overlay"), ("Альфа-канал", "alpha"), ("На чёрном", "black"),
                                    ("На белом", "white")))
        self.original_alpha = QCheckBox("Исходная альфа")
        self.original_alpha.setToolTip("Показать результат выделения до ручных правок.")
        preview = _form()
        preview.addRow("Просмотр матте", self.preview_mode)
        column.addLayout(preview)
        column.addWidget(self.original_alpha)

        column.addWidget(QLabel("Контур и альфа", objectName="section"))
        self.edit_scope = _combo((("Весь диапазон", "range"), ("Текущий кадр", "frame")))
        self.outline = _spin(-64, 64, fractional=True)
        self.outline.setToolTip("Отрицательные значения сжимают контур, положительные расширяют.")
        self.feather = _spin(0, 64, fractional=True)
        self.feather.setToolTip("Ширина смягчения кромки в пикселях исходника.")
        self.black_level = _spin(0, 99, suffix=" %")
        self.white_level = _spin(1, 100, 100, " %")
        self.chatter = _spin(0, 100, suffix=" %")
        self.chatter.setToolTip("Степень подавления дрожания контура между соседними кадрами.")
        self.holdout = _combo((("Без исключения", None),))
        self.holdout.setToolTip("Вычесть альфу другого рассчитанного объекта из текущего матте.")
        self._holdout_items = ()
        self.reset_adjustments = QPushButton("Сбросить настройки")
        form = _form()
        for name, control in (
            ("Применить к", self.edit_scope),
            ("Смещение контура", self.outline),
            ("Смягчение", self.feather),
            ("Чёрная точка", self.black_level),
            ("Белая точка", self.white_level),
            ("Стабилизация края", self.chatter),
            ("Маска исключения", self.holdout),
        ):
            form.addRow(name, control)
        column.addLayout(form)
        column.addWidget(self.reset_adjustments)

        column.addWidget(QLabel("Кисть уточнения", objectName="section"))
        self.trimap_tool = _combo((("Без кисти", None), ("Объект", "foreground"), ("Фон", "background"),
                                   ("Уточнить край", "unknown")))
        self.trimap_tool.setToolTip("Пометьте достоверный объект, фон или область для пересчёта альфы.")
        self.trimap_radius = _spin(1, 256, 12)
        self.trimap_refine = QPushButton("Уточнить")
        self.trimap_refine.setToolTip("Уточнить альфу по мазкам этого кадра.")
        self.trimap_clear = QPushButton("Очистить")
        self.trimap_clear.setToolTip("Очистить мазки этого кадра.")
        brush = _form()
        brush.addRow("Режим кисти", self.trimap_tool)
        brush.addRow("Радиус кисти", self.trimap_radius)
        column.addLayout(brush)
        column.addLayout(_pair(self.trimap_refine, self.trimap_clear))
        column.addStretch(1)

        self.settings_controls = (
            self.outline, self.feather, self.black_level, self.white_level, self.chatter, self.holdout,
        )
        self.edit_controls = (
            self.edit_scope, *self.settings_controls, self.reset_adjustments,
            self.trimap_tool, self.trimap_radius, self.trimap_refine, self.trimap_clear,
        )
        return page

    def set_objects(self, objects, selected):
        objects = tuple(objects)
        with QSignalBlocker(self.objects):
            self.objects.clear()
            for obj in objects:
                self.objects.addItem(obj.name, obj.id)
            self.objects.setCurrentIndex(self.objects.findData(selected) if selected else (0 if objects else -1))

    def set_holdouts(self, options, selected):
        options = tuple(options)
        with QSignalBlocker(self.holdout):
            if options != self._holdout_items:
                while self.holdout.count() > 1:
                    self.holdout.removeItem(1)
                for ident, name in options:
                    self.holdout.addItem(name, ident)
                self._holdout_items = options
            self.holdout.setCurrentIndex(max(0, self.holdout.findData(selected)))
