"""Author the interface profile from a source checkout."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys
from uuid import uuid4

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QFormLayout, QFrame, QHeaderView, QHBoxLayout, QInputDialog, QLabel, QLayout, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
    QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camtrack import APP_ICON
from camtrack.live_ui_profile import live_profile_path
from camtrack.node_catalog import _builtins
from camtrack.theme import apply_theme
from camtrack.translations import ENGLISH
from camtrack.ui_profile import (
    PROFILE_PATH, default_menu, menu_commands, read_profile, save_profile, validate_profile,
)


_KEY = Qt.ItemDataRole.UserRole
_LANGUAGES = (("ru", "Русский"), ("en", "English"))
_ENTRY_TYPES = {"menu": "Меню", "command": "Команда", "node": "Добавление ноды", "separator": "Разделитель"}


def _labels(source, overrides=None):
    if isinstance(source, str):
        source = {"ru": source, "en": ENGLISH.get(source, source)}
    return {**source, **(overrides or {})}


def _global_labels(profile, source):
    return _labels(source, profile.get("texts", {}).get(source))


def _write_override(mapping, key, value, original):
    if value == original:
        mapping.pop(key, None)
    else:
        mapping[key] = value


def _label_changes(values, source):
    base = _labels(source)
    return {language: value for language, value in values.items() if value != base[language]}


def _text(value):
    if type(value) is bool:
        return "Да" if value else "Нет"
    return str(value)


def _caption(value):
    result = QLabel(value)
    result.setTextFormat(Qt.TextFormat.PlainText)
    return result


def _search(placeholder):
    field = QLineEdit()
    field.setPlaceholderText(placeholder)
    field.setClearButtonEnabled(True)
    return field


def _button(label, action, layout):
    button = QPushButton(label)
    button.clicked.connect(action)
    layout.addWidget(button)
    return button


def _table(headers):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(25)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.setAlternatingRowColors(True)
    table.setWordWrap(False)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    return table


def _cell(value, *, key=None, editable=False):
    item = QTableWidgetItem(value)
    if key is not None:
        item.setData(_KEY, key)
    if not editable:
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    item.setToolTip(value)
    return item


def _move(table, distance):
    source = table.currentRow()
    if source < 0 or not 0 <= source + distance < table.rowCount():
        return
    row = [table.takeItem(source, column) for column in range(table.columnCount())]
    table.removeRow(source)
    target = source + distance
    table.insertRow(target)
    for column, cell in enumerate(row):
        table.setItem(target, column, cell)
    table.selectRow(target)


class ParameterDialog(QDialog):
    def __init__(self, parameter, settings, profile, parent):
        super().__init__(parent)
        self.setWindowTitle(parameter.label or parameter.key)
        self.resize(610, 460 if parameter.choices else 280)
        self.parameter = parameter
        self.settings = dict(settings)
        self.profile = profile
        self.fields = {}
        self.choice_table = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        form.addRow("Ключ", _caption(parameter.key))
        for key, title, source in (
            ("label", "Подпись", parameter.label),
            ("suffix", "Единицы", parameter.suffix),
            ("special", "Особое значение", parameter.special_value_text or ""),
        ):
            values = _labels(_global_labels(profile, source), settings.get(key))
            fields = self.fields[key] = {}
            for language, label in _LANGUAGES:
                field = fields[language] = QLineEdit(values[language])
                form.addRow(f"{title} · {label}", field)
        default = settings.get("default", parameter.default)
        self.default_value = self._default_editor(default)
        form.addRow("По умолчанию", self.default_value)

        if parameter.choices:
            layout.addWidget(_caption("Варианты в порядке отображения"))
            table = self.choice_table = _table(("Значение", "Русский", "English"))
            table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            options = self._options()
            table.setRowCount(len(options))
            for row, option in enumerate(options):
                value = option["value"]
                source = self._choice_source(value)
                labels = _labels(_global_labels(profile, source), option.get("label"))
                table.setItem(row, 0, _cell(_text(value), key=value))
                for column, (language, _) in enumerate(_LANGUAGES, 1):
                    table.setItem(row, column, _cell(labels[language], editable=True))
            layout.addWidget(table, 1)
            row = QHBoxLayout()
            _button("Выше", lambda: _move(table, -1), row)
            _button("Ниже", lambda: _move(table, 1), row)
            row.addStretch()
            layout.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Применить")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _choice_source(self, value):
        return next(title for title, code in self.parameter.choices if type(code) is type(value) and code == value)

    def _options(self):
        return self.settings.get("choices") or [
            {"value": value, "label": {}} for _, value in self.parameter.choices
        ]

    def _default_editor(self, default):
        parameter = self.parameter
        if parameter.choices:
            editor = QComboBox()
            for option in self._options():
                value = option["value"]
                label = _labels(_global_labels(self.profile, self._choice_source(value)), option.get("label"))["ru"]
                editor.addItem(f"{label} · {_text(value)}" if label != _text(value) else label, value)
                if type(value) is type(default) and value == default:
                    editor.setCurrentIndex(editor.count() - 1)
            return editor
        if type(parameter.default) is bool:
            editor = QCheckBox("Включено")
            editor.setChecked(default)
            return editor
        if type(parameter.default) is int:
            editor = QSpinBox()
            editor.setRange(parameter.minimum, parameter.maximum)
            editor.setSingleStep(parameter.step or 1)
            editor.setValue(default)
            return editor
        editor = QLineEdit(str(default))
        if type(parameter.default) is float:
            editor.setToolTip(f"Диапазон {parameter.minimum:g}–{parameter.maximum:g}")
        return editor

    def accept(self):
        parameter, editor = self.parameter, self.default_value
        if isinstance(editor, QComboBox):
            default = editor.currentData()
        elif isinstance(editor, QCheckBox):
            default = editor.isChecked()
        elif isinstance(editor, QSpinBox):
            default = editor.value()
        elif type(parameter.default) is float:
            try:
                default = float(editor.text().replace(",", "."))
            except ValueError:
                default = None
        else:
            default = editor.text()
        if not parameter.accepts(default):
            QMessageBox.warning(self, "Недопустимое значение", f"Проверьте значение параметра {parameter.key}.")
            return
        values = {}
        _write_override(values, "default", default, parameter.default)
        for key, source in (("label", parameter.label), ("suffix", parameter.suffix),
                            ("special", parameter.special_value_text or "")):
            changes = _label_changes({code: widget.text() for code, widget in self.fields[key].items()},
                                     _global_labels(self.profile, source))
            if changes:
                values[key] = changes
        if self.choice_table is not None:
            choices = []
            for row in range(self.choice_table.rowCount()):
                value = self.choice_table.item(row, 0).data(_KEY)
                labels = {language: self.choice_table.item(row, column).text()
                          for column, (language, _) in enumerate(_LANGUAGES, 1)}
                labels = _label_changes(labels, _global_labels(self.profile, self._choice_source(value)))
                choices.append({"value": value, "label": labels})
            baseline = [{"value": value, "label": {}} for _, value in parameter.choices]
            _write_override(values, "choices", choices, baseline)
        self.values = values
        super().accept()


class NodePane(QWidget):
    def __init__(self, profile, changed):
        super().__init__()
        self.profile, self.changed = profile, changed
        self.definitions = _builtins()
        self.groups = sorted({definition.spec.group for definition in self.definitions.values()})
        self.items = {}
        layout = QHBoxLayout(self)
        splitter = QSplitter()
        layout.addWidget(splitter)

        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 5, 0)
        self.filter = _search("Поиск по имени, группе или ключу")
        side.addWidget(self.filter)
        self.nodes = QListWidget()
        self.nodes.setAlternatingRowColors(True)
        side.addWidget(self.nodes, 1)
        splitter.addWidget(sidebar)
        self.details = QScrollArea()
        self.details.setWidgetResizable(True)
        splitter.addWidget(self.details)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([330, 750])

        for kind, definition in sorted(self.definitions.items(), key=lambda pair: (pair[1].spec.group, pair[1].order)):
            item = self.items[kind] = QListWidgetItem()
            item.setData(_KEY, kind)
            self.nodes.addItem(item)
            self._refresh_item(kind)
        self.nodes.currentItemChanged.connect(self._show)
        self.filter.textChanged.connect(self._filter_nodes)
        self.nodes.setCurrentRow(0)

    def _changes(self, kind):
        return self.profile.get("nodes", {}).get(kind, {})

    def _set_changes(self, kind, key, value, default):
        nodes = self.profile.setdefault("nodes", {})
        options = nodes.setdefault(kind, {})
        _write_override(options, key, value, default)
        if not options:
            nodes.pop(kind)
        if not nodes:
            self.profile.pop("nodes")
        self._refresh_item(kind)
        self.changed()

    def _refresh_item(self, kind):
        spec = self.definitions[kind].spec
        changes = self._changes(kind)
        name = _labels(_global_labels(self.profile, spec.title), changes.get("title"))
        group = changes.get("group", spec.group)
        item = self.items[kind]
        item.setText(name["ru"])
        item.setToolTip(f"{name['en']}\n{group}\n{kind}")

    def _filter_nodes(self, query):
        term = query.casefold().strip()
        visible = []
        for item in self.items.values():
            matches = term in f"{item.text()} {item.toolTip()}".casefold()
            item.setHidden(not matches)
            if matches:
                visible.append(item)
        if self.nodes.currentItem() not in visible:
            self.nodes.setCurrentItem(visible[0] if visible else None)

    def _show(self, item, _previous=None):
        previous = self.details.takeWidget()
        if previous is not None:
            previous.deleteLater()
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        layout.setContentsMargins(16, 4, 8, 8)
        layout.setSpacing(9)
        if item is None:
            layout.addWidget(_caption("Нет нод, соответствующих поиску"))
            layout.addStretch()
            self.details.setWidget(page)
            return
        kind = item.data(_KEY)
        definition = self.definitions[kind]
        spec = definition.spec
        options = self._changes(kind)
        form = QFormLayout()
        layout.addLayout(form)
        form.addRow("Ключ ноды", _caption(kind))
        self._edit_label(form, kind, "title", "Название", spec.title)
        group = QComboBox()
        group.setEditable(True)
        group.addItems(self.groups)
        group.setEditText(options.get("group", spec.group))
        group.editTextChanged.connect(lambda value: self._set_changes(kind, "group", value, spec.group))
        form.addRow("Раздел каталога", group)
        order = QSpinBox()
        order.setRange(-1_000_000, 1_000_000)
        order.setValue(options.get("order", definition.order))
        order.valueChanged.connect(lambda value: self._set_changes(kind, "order", value, definition.order))
        form.addRow("Порядок в разделе", order)
        if definition.family or options.get("family") or options.get("preset"):
            self._edit_label(form, kind, "family", "Семейство", definition.family)
            self._edit_label(form, kind, "preset", "Вариант", definition.preset)

        if spec.parameters:
            self._parameters(layout, kind, spec)
        if spec.inputs or spec.outputs:
            self._ports(layout, kind, spec)
        row = QHBoxLayout()
        _button("Сбросить правки ноды", lambda: self._reset(kind), row)
        row.addStretch()
        layout.addLayout(row)
        layout.addStretch()
        self.details.setWidget(page)

    def _edit_label(self, form, kind, key, label, source):
        values = _labels(_global_labels(self.profile, source), self._changes(kind).get(key))
        for language, caption in _LANGUAGES:
            editor = QLineEdit(values[language])
            editor.textChanged.connect(lambda value, code=language: self._change_label(kind, key, code, value, source))
            form.addRow(f"{label} · {caption}", editor)

    def _change_label(self, kind, key, language, value, source):
        changes = dict(self._changes(kind).get(key, {}))
        _write_override(changes, language, value, _global_labels(self.profile, source)[language])
        self._set_changes(kind, key, changes, {})

    def _ports(self, layout, kind, spec):
        layout.addWidget(_caption("Подписи портов"))
        table = _table(("Порт", "Русский", "English"))
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        ports = [(key, port) for key in ("inputs", "outputs") for port in getattr(spec, key)]
        table.setRowCount(len(ports))
        table.setMinimumHeight(min(200, 25 + 25 * len(ports)))
        for row, (direction, port) in enumerate(ports):
            values = _labels(_global_labels(self.profile, port.label),
                             self._changes(kind).get(direction, {}).get(port.key))
            label = "Вход" if direction == "inputs" else "Выход"
            table.setItem(row, 0, _cell(f"{label} · {port.key}"))
            for column, (language, _) in enumerate(_LANGUAGES, 1):
                table.setItem(row, column, _cell(values[language], editable=True))

        def changed(item):
            if item.column() == 0:
                return
            direction, port = ports[item.row()]
            language = _LANGUAGES[item.column() - 1][0]
            options = dict(self._changes(kind).get(direction, {}))
            labels = dict(options.get(port.key, {}))
            _write_override(labels, language, item.text(), _global_labels(self.profile, port.label)[language])
            _write_override(options, port.key, labels, {})
            self._set_changes(kind, direction, options, {})

        table.itemChanged.connect(changed)
        layout.addWidget(table)

    def _parameters(self, layout, kind, spec):
        layout.addWidget(_caption("Параметры"))
        table = _table(("Ключ", "Русский", "English", "По умолчанию"))
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        table.setMinimumHeight(min(350, 25 + 25 * len(spec.parameters)))
        baseline = [parameter.key for parameter in spec.parameters]
        parameters = {parameter.key: parameter for parameter in spec.parameters}
        layout.addWidget(table)

        def populate(selection=0):
            options = self._changes(kind)
            configured = options.get("parameter_order", ())
            order = [*configured, *(key for key in baseline if key not in configured)]
            table.setRowCount(len(order))
            for row, key in enumerate(order):
                parameter = parameters[key]
                settings = options.get("parameters", {}).get(key, {})
                labels = _labels(_global_labels(self.profile, parameter.label), settings.get("label"))
                default = settings.get("default", parameter.default)
                table.setItem(row, 0, _cell(key, key=key))
                table.setItem(row, 1, _cell(labels["ru"]))
                table.setItem(row, 2, _cell(labels["en"]))
                table.setItem(row, 3, _cell(_text(default)))
            table.selectRow(selection)

        def edit():
            row = table.currentRow()
            if row < 0:
                return
            key = table.item(row, 0).data(_KEY)
            options = dict(self._changes(kind).get("parameters", {}))
            dialog = ParameterDialog(parameters[key], options.get(key, {}), self.profile, self)
            if dialog.exec():
                _write_override(options, key, dialog.values, {})
                self._set_changes(kind, "parameters", options, {})
                populate(row)

        def reorder(distance):
            _move(table, distance)
            order = [table.item(row, 0).data(_KEY) for row in range(table.rowCount())]
            self._set_changes(kind, "parameter_order", order, baseline)

        row = QHBoxLayout()
        _button("Редактировать…", edit, row)
        _button("Выше", lambda: reorder(-1), row)
        _button("Ниже", lambda: reorder(1), row)
        row.addStretch()
        layout.addLayout(row)
        table.itemDoubleClicked.connect(lambda _item: edit())
        populate()

    def _reset(self, kind):
        options = self.profile.get("nodes", {})
        options.pop(kind, None)
        if not options:
            self.profile.pop("nodes", None)
        self._refresh_item(kind)
        self._show(self.items[kind])
        self.changed()

    def reload_labels(self):
        for kind in self.items:
            self._refresh_item(kind)
        self._show(self.nodes.currentItem())


def _entries(rows, path=()):
    for row in rows:
        yield row, rows, path
        yield from _entries(row.get("children", ()), (*path, row["id"]))


class MenuPane(QWidget):
    def __init__(self, profile, changed):
        super().__init__()
        self.profile, self.changed = profile, changed
        self.default = default_menu()
        self.commands = menu_commands()
        self.definitions = _builtins()
        self.entries = deepcopy(profile.get("menu", self.default))
        self.defaults = {row["id"]: row.get("label", {}) for row, _, _ in _entries(self.default)}
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        layout.addLayout(toolbar)
        add = QPushButton("Добавить")
        add_menu = QMenu(add)
        for label, kind in (
            ("Меню в верхней строке", "root"), ("Подменю", "menu"), ("Команду приложения", "command"),
            ("Добавление ноды", "node"), ("Разделитель", "separator"),
        ):
            add_menu.addAction(label, lambda _checked=False, entry_type=kind: self._add(entry_type))
        add.setMenu(add_menu)
        toolbar.addWidget(add)
        self.remove = _button("Удалить", self._remove, toolbar)
        self.up = _button("Выше", lambda: self._reorder(-1), toolbar)
        self.down = _button("Ниже", lambda: self._reorder(1), toolbar)
        self.move = _button("Переместить…", self._move, toolbar)
        toolbar.addStretch()
        _button("Сбросить меню", self._reset, toolbar)

        splitter = QSplitter()
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(("Русский", "English", "Тип"))
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setAlternatingRowColors(True)
        splitter.addWidget(self.tree)
        self.details = QWidget()
        form = QFormLayout(self.details)
        self.id_label = _caption("")
        form.addRow("Ключ", self.id_label)
        self.target = QComboBox()
        self.target.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.target.setMinimumContentsLength(24)
        form.addRow("Действие", self.target)
        self.fields = {}
        for language, label in _LANGUAGES:
            editor = self.fields[language] = QLineEdit()
            editor.textChanged.connect(lambda value, code=language: self._rename(code, value))
            form.addRow(label, editor)
        splitter.addWidget(self.details)
        splitter.setSizes([650, 420])
        layout.addWidget(splitter, 1)
        self.target.currentIndexChanged.connect(self._change_target)
        self.tree.currentItemChanged.connect(self._show)
        self._populate()

    def _get(self, ident=None):
        item = self.tree.currentItem()
        if ident is None and item is not None:
            ident = item.data(0, _KEY)
        return next(((row, parent, path) for row, parent, path in _entries(self.entries) if row["id"] == ident), None)

    def _base(self, row):
        if row["type"] == "command":
            return self.commands[row["command"]]
        if row["type"] == "node":
            kind = row["node"]
            source = self.definitions[kind].spec.title
            return _labels(_global_labels(self.profile, source), self.profile.get("nodes", {}).get(kind, {}).get("title"))
        if row["type"] == "separator":
            return {"ru": "Разделитель", "en": "Separator"}
        return self.defaults.get(row["id"], {"ru": "Новое меню", "en": "New menu"})

    def _visible_labels(self, row):
        base = self._base(row)
        overrides = row.get("label", {})
        if row["type"] in ("menu", "command"):
            overrides = {key: value for key, value in overrides.items() if value != base.get(key)}
            base = _labels(base, self.profile.get("texts", {}).get(base["ru"]))
        return _labels(base, overrides)

    def _item_text(self, item, row):
        labels = self._visible_labels(row)
        for column, value in enumerate((labels["ru"], labels["en"], _ENTRY_TYPES[row["type"]])):
            item.setText(column, value)
            item.setToolTip(column, value)
        item.setToolTip(0, f"{labels['ru']}\n{row['id']}")

    def _populate(self, selected=None):
        self.tree.clear()
        wanted = None
        items = {}
        for row, _, ancestors in _entries(self.entries):
            parent = items[ancestors[-1]] if ancestors else self.tree
            item = items[row["id"]] = QTreeWidgetItem(parent)
            item.setData(0, _KEY, row["id"])
            self._item_text(item, row)
            if row["id"] == selected:
                wanted = item
        self.tree.expandAll()
        self.tree.setCurrentItem(wanted or self.tree.topLevelItem(0))
        if self.tree.currentItem() is None:
            self._show(None)

    def _show(self, _item, _previous=None):
        data = self._get()
        self.details.setVisible(data is not None)
        self.remove.setEnabled(data is not None)
        self.up.setEnabled(data is not None and data[1].index(data[0]) > 0)
        self.down.setEnabled(data is not None and data[1].index(data[0]) < len(data[1]) - 1)
        self.move.setEnabled(data is not None)
        if data is None:
            return
        row, _, _ = data
        kind = row["type"]
        self.id_label.setText(row["id"])
        self.target.setEnabled(kind in ("command", "node"))
        with QSignalBlocker(self.target):
            self.target.clear()
            if kind == "command":
                for key, labels in sorted(self.commands.items(), key=lambda pair: pair[1]["ru"]):
                    self.target.addItem(f"{labels['ru']} · {key}", key)
            elif kind == "node":
                for key, definition in sorted(self.definitions.items(), key=lambda pair: pair[1].spec.title):
                    self.target.addItem(f"{definition.spec.title} · {key}", key)
            else:
                self.target.addItem(_ENTRY_TYPES[kind])
            if self.target.isEnabled():
                self.target.setCurrentIndex(self.target.findData(row[kind]))
        self._fill_labels(row)

    def _fill_labels(self, row):
        labels = self._visible_labels(row)
        for language, field in self.fields.items():
            field.setEnabled(row["type"] != "separator")
            with QSignalBlocker(field):
                field.setText(labels[language])

    def _commit(self):
        _write_override(self.profile, "menu", self.entries, self.default)
        self.changed()

    def _rename(self, language, value):
        data = self._get()
        if data is None:
            return
        row = data[0]
        labels = dict(row.get("label", {}))
        if row["type"] == "menu" or row["id"] in self.defaults:
            labels[language] = value
        else:
            _write_override(labels, language, value, self._base(row)[language])
        _write_override(row, "label", labels, {})
        self._item_text(self.tree.currentItem(), row)
        self._commit()

    def _change_target(self):
        data = self._get()
        if data is None:
            return
        row = data[0]
        kind = row["type"]
        target = self.target.currentData()
        if kind in ("command", "node") and target is not None and target != row[kind]:
            baseline = self._base(row)
            labels = {key: value for key, value in row.get("label", {}).items() if value != baseline.get(key)}
            _write_override(row, "label", labels, {})
            row[kind] = target
            self._fill_labels(row)
            self._item_text(self.tree.currentItem(), row)
            self._commit()

    def _add(self, entry_type):
        kind = "menu" if entry_type == "root" else entry_type
        row = {"type": kind, "id": "custom_" + uuid4().hex[:12]}
        if kind == "menu":
            row.update(label={"ru": "Новое меню", "en": "New menu"}, children=[])
        elif kind == "command":
            row["command"] = next(iter(self.commands))
        elif kind == "node":
            row["node"] = next(iter(self.definitions))
        if entry_type == "root":
            self.entries.append(row)
        else:
            data = self._get()
            if data is None:
                QMessageBox.information(self, "Добавление пункта", "Сначала создайте меню в верхней строке.")
                return
            current, siblings, _ = data
            if current["type"] == "menu":
                current.setdefault("children", []).append(row)
            else:
                siblings.insert(siblings.index(current) + 1, row)
        self._commit()
        self._populate(row["id"])
        if kind != "separator":
            control = self.target if kind in ("command", "node") else self.fields["ru"]
            control.setFocus()
            if isinstance(control, QLineEdit):
                control.selectAll()

    def _remove(self):
        row, siblings, parents = self._get()
        index = siblings.index(row)
        siblings.remove(row)
        replacement = siblings[min(index, len(siblings) - 1)]["id"] if siblings else (parents[-1] if parents else None)
        self._commit()
        self._populate(replacement)

    def _reorder(self, distance):
        row, siblings, _ = self._get()
        index = siblings.index(row)
        if 0 <= index + distance < len(siblings):
            siblings.insert(index + distance, siblings.pop(index))
            self._commit()
            self._populate(row["id"])

    def _move(self):
        row, siblings, parents = self._get()
        choices = {}
        if row["type"] == "menu" and parents:
            choices["Верхняя строка"] = None
        for menu, _, ancestry in _entries(self.entries):
            if (menu["type"] == "menu" and menu is not row and row["id"] not in ancestry
                    and menu.get("children") is not siblings):
                titles = [self._visible_labels(self._get(key)[0])["ru"] for key in (*ancestry, menu["id"])]
                choices[f"{' › '.join(titles)} · {menu['id']}"] = menu
        if not choices:
            QMessageBox.information(self, "Перемещение", "Нет другого подходящего меню.")
            return
        target, accepted = QInputDialog.getItem(self, "Перемещение", "Назначение", list(choices), editable=False)
        if accepted:
            selected = choices[target]
            destination = self.entries if selected is None else selected.setdefault("children", [])
            siblings.remove(row)
            destination.append(row)
            self._commit()
            self._populate(row["id"])

    def _reset(self):
        self.entries = deepcopy(self.default)
        self._commit()
        self._populate()

    def reload_labels(self):
        current = self.tree.currentItem()
        self._populate(current.data(0, _KEY) if current is not None else None)


class TextPane(QWidget):
    def __init__(self, profile, changed):
        super().__init__()
        self.profile, self.changed = profile, changed
        self.sources = sorted(ENGLISH, key=str.casefold)
        layout = QVBoxLayout(self)
        self.filter = _search("Поиск по ключу или переводу")
        self.filter.textChanged.connect(self._filter_texts)
        layout.addWidget(self.filter)
        self.table = _table(("Исходный текст", "Русский", "English"))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setRowCount(len(self.sources))
        layout.addWidget(self.table, 1)
        for row in range(len(self.sources)):
            self._refresh_row(row)
        self.table.currentCellChanged.connect(lambda *_args: self._show())
        self.editors = {}
        row = QHBoxLayout()
        for language, label in _LANGUAGES:
            column = QVBoxLayout()
            column.addWidget(_caption(label))
            editor = self.editors[language] = QPlainTextEdit()
            editor.setFixedHeight(100)
            editor.textChanged.connect(lambda code=language: self._change(code))
            column.addWidget(editor)
            row.addLayout(column, 1)
        layout.addLayout(row)
        buttons = QHBoxLayout()
        _button("Сбросить текст", self._reset, buttons)
        buttons.addStretch()
        layout.addLayout(buttons)
        if self.sources:
            self.table.selectRow(0)

    def _values(self, source):
        return _labels(source, self.profile.get("texts", {}).get(source))

    def _refresh_row(self, index):
        source = self.sources[index]
        values = self._values(source)
        for column, value in enumerate((source, values["ru"], values["en"])):
            self.table.setItem(index, column, _cell(value.replace("\n", " "), key=value))

    def _filter_texts(self, query):
        query = query.casefold().strip()
        first = None
        for row, source in enumerate(self.sources):
            visible = query in f"{source} {' '.join(self._values(source).values())}".casefold()
            self.table.setRowHidden(row, not visible)
            if visible and first is None:
                first = row
        if first is None:
            self.table.setCurrentCell(-1, -1)
        elif self.table.currentRow() < 0 or self.table.isRowHidden(self.table.currentRow()):
            self.table.selectRow(first)

    def _show(self):
        row = self.table.currentRow()
        labels = self._values(self.sources[row]) if row >= 0 else {"ru": "", "en": ""}
        for language, editor in self.editors.items():
            editor.setEnabled(row >= 0)
            with QSignalBlocker(editor):
                editor.setPlainText(labels[language])

    def _change(self, language):
        row = self.table.currentRow()
        if row < 0:
            return
        source = self.sources[row]
        options = self.profile.setdefault("texts", {})
        values = dict(options.get(source, {}))
        _write_override(values, language, self.editors[language].toPlainText(), _labels(source)[language])
        _write_override(options, source, values, {})
        if not options:
            self.profile.pop("texts")
        self._refresh_row(row)
        self.changed()

    def _reset(self):
        row = self.table.currentRow()
        if row < 0:
            return
        options = self.profile.get("texts", {})
        options.pop(self.sources[row], None)
        if not options:
            self.profile.pop("texts", None)
        self._refresh_row(row)
        self._show()
        self.changed()


class InterfaceEditor(QMainWindow):
    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        self.profile = read_profile(self.path)
        validate_profile(self.profile)
        self.saved = deepcopy(self.profile)
        self.resize(1150, 810)
        self.setMinimumSize(720, 530)
        self.setWindowTitle("AR:S_Track · Редактор интерфейса[*]")
        self.setWindowIcon(QIcon(str(APP_ICON)))
        frame = QWidget()
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(15, 12, 15, 12)
        layout.setSpacing(10)
        self.setCentralWidget(frame)

        title = _caption("Редактор интерфейса")
        title.setObjectName("product")
        layout.addWidget(title)
        self.tabs = QTabWidget()
        self.node_pane = NodePane(self.profile, self._changed)
        self.menu_pane = MenuPane(self.profile, self._changed)
        self.text_pane = TextPane(self.profile, self._changed)
        self.tabs.addTab(self.node_pane, "Ноды")
        self.tabs.addTab(self.menu_pane, "Меню")
        self.tabs.addTab(self.text_pane, "Тексты")
        self.tabs.currentChanged.connect(self._reload_tab)
        layout.addWidget(self.tabs, 1)

        border = QFrame(objectName="hairline")
        border.setFixedHeight(1)
        layout.addWidget(border)
        row = QHBoxLayout()
        details = QVBoxLayout()
        self.status = _caption("")
        details.addWidget(self.status)
        path_label = _caption(str(self.path))
        path_label.setObjectName("muted")
        path_label.setToolTip(str(self.path))
        path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        details.addWidget(path_label)
        row.addLayout(details, 1)
        _button("Проверить", self._check, row)
        _button("Сохранить профиль", self._save, row)
        apply = _button("Применить", self._apply, row)
        apply.setObjectName("primary")
        apply.setToolTip("Сохранить профиль и обновить интерфейс открытой AR:S_Track")
        layout.addLayout(row)
        save = QShortcut(QKeySequence.StandardKey.Save, self)
        save.activated.connect(self._save)
        self._changed()

    def _reload_tab(self, index):
        if index == 0:
            self.node_pane.reload_labels()
        elif index == 1:
            self.menu_pane.reload_labels()

    def _changed(self):
        dirty = self.profile != self.saved
        self.setWindowModified(dirty)
        self.status.setText("Есть несохранённые изменения" if dirty else "Профиль готов к редактированию")

    def _check(self):
        try:
            validate_profile(self.profile)
        except ValueError as error:
            QMessageBox.warning(self, "Профиль не прошёл проверку", str(error))
        else:
            self.status.setText("Профиль прошёл проверку")

    def _save(self):
        try:
            save_profile(self.path, self.profile)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Ошибка сохранения профиля", str(error))
            return False
        self.saved = deepcopy(self.profile)
        self.setWindowModified(False)
        self.status.setText("Профиль сохранён.")
        return True

    def _apply(self):
        if not self._save():
            return False
        try:
            live_path = live_profile_path()
            if self.path.resolve() != live_path.resolve():
                save_profile(live_path, self.profile)
        except (OSError, ValueError) as error:
            self.status.setText("Профиль сохранён. Ошибка применения.")
            QMessageBox.warning(self, "Ошибка применения профиля", str(error))
            return False
        self.status.setText("Профиль сохранён и передан в AR:S_Track.")
        return True

    def closeEvent(self, event):
        if not self.isWindowModified():
            return
        dialog = QMessageBox(QMessageBox.Icon.Question, "Закрыть редактор",
                             "Сохранить изменения профиля перед закрытием?", parent=self)
        buttons = QMessageBox.StandardButton
        dialog.setStandardButtons(buttons.Save | buttons.Discard | buttons.Cancel)
        for button, label in ((buttons.Save, "Сохранить"), (buttons.Discard, "Закрыть без сохранения"),
                              (buttons.Cancel, "Отмена")):
            dialog.button(button).setText(label)
        dialog.setDefaultButton(buttons.Save)
        choice = dialog.exec()
        if choice == buttons.Cancel or choice == buttons.Save and not self._save():
            event.ignore()


def main():
    parser = argparse.ArgumentParser(description="Редактор профиля интерфейса AR:S_Track")
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH, help="Путь к файлу профиля")
    options = parser.parse_args()
    app = QApplication([sys.argv[0]])
    app.setApplicationName("Редактор интерфейса AR:S_Track")
    apply_theme(app, "graphite")
    try:
        window = InterfaceEditor(options.profile.resolve())
    except (OSError, ValueError) as error:
        QMessageBox.critical(None, "Ошибка открытия профиля", str(error))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
