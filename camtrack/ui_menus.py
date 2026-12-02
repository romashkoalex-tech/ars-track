"""Arrange the application's existing commands from an authored interface profile."""

import logging

from PySide6.QtCore import QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu

from .node_catalog import CATALOG
from .ui_profile import _base_menu, _validate_menu, current_profile, menu_rows, profile_text


_MENU_KEY = "interfaceMenuId"
_COMMAND_KEY = "interfaceCommandId"


def identify_menu(menu, key):
    menu.setProperty(_MENU_KEY, key)
    return menu


def identify_command(action, key):
    action.setProperty(_COMMAND_KEY, key)
    return action


class MenuProfile:
    """Keep original menus and commands available across profile changes."""

    def __init__(self, window):
        self.bar = window.menuBar()
        self.editor = window.node_editor
        self._stock_layout = []
        self._stock_menus = {}
        self._stock_commands = {}
        self._temporary = []
        self._connections = []
        self._capture(self.bar)

    def _capture(self, parent):
        actions = tuple(parent.actions())
        self._stock_layout.append((parent, actions))
        for action in actions:
            if (menu := action.menu()) is not None:
                key = menu.property(_MENU_KEY)
                if key:
                    self._stock_menus[key] = menu
                self._capture(menu)
            elif key := action.property(_COMMAND_KEY):
                self._stock_commands[key] = action

    @staticmethod
    def _detach(parent):
        if isinstance(parent, QMenu):
            parent.hide()
        for action in parent.actions():
            parent.removeAction(action)

    def _clear(self):
        for connection in self._connections:
            QObject.disconnect(connection)
        self._connections.clear()
        for parent, _ in self._stock_layout:
            self._detach(parent)
        for item in reversed(self._temporary):
            if isinstance(item, QMenu):
                self._detach(item)
            item.deleteLater()
        self._temporary.clear()

    def _command_alias(self, source, parent):
        action = QAction(parent)
        action.triggered.connect(source.trigger)

        def sync():
            action.setIcon(source.icon())
            action.setEnabled(source.isEnabled())
            action.setVisible(source.isVisible())
            action.setCheckable(source.isCheckable())
            action.setChecked(source.isChecked())

        self._temporary.append(action)
        self._connections.append(source.changed.connect(sync))
        sync()
        return action

    def _node_action(self, parent, node):
        action = parent.addAction("")
        editor = self.editor

        def sync():
            action.setEnabled(editor.add.isEnabled())

        def add_node():
            if editor.add.isEnabled():
                editor.canvas.add_node(node)

        action.triggered.connect(add_node)
        self._connections.append(parent.aboutToShow.connect(sync))
        self._temporary.append(action)
        return action

    def apply(self):
        rows = current_profile().get("menu")
        if rows is not None:
            try:
                _validate_menu(rows, CATALOG)
            except (TypeError, ValueError) as error:
                logging.getLogger(__name__).warning("Could not configure the application menu: %s", error)
                rows = None

        self._clear()
        if rows is None:
            for parent, children in self._stock_layout:
                parent.addActions(children)
            return ()

        defaults = {row["id"]: row.get("label", {}) for row in menu_rows(_base_menu())}
        bindings = []
        used_commands = set()

        def bind(setter, row, baseline, source):
            overrides = {lang: label for lang, label in row.get("label", {}).items() if label != baseline.get(lang)}
            bindings.append((setter, profile_text(source, overrides)))

        def populate(parent, items):
            for row in items:
                ident, kind = row["id"], row["type"]
                if kind == "menu":
                    menu = self._stock_menus.get(ident)
                    if menu is None:
                        menu = identify_menu(QMenu(self.bar), ident)
                        self._temporary.append(menu)
                    # Adding its existing action preserves the menu's ownership in PySide.
                    parent.addAction(menu.menuAction())
                    baseline = defaults.get(ident, {})
                    bind(menu.setTitle, row, baseline, baseline.get("ru", ""))
                    populate(menu, row.get("children", ()))
                elif kind == "separator":
                    self._temporary.append(parent.addSeparator())
                elif kind == "command":
                    command = row["command"]
                    original = self._stock_commands.get(command)
                    if original is None:
                        continue
                    action = self._command_alias(original, parent) if command in used_commands else original
                    used_commands.add(command)
                    parent.addAction(action)
                    baseline = defaults[command]
                    bind(action.setText, row, baseline, baseline["ru"])
                else:
                    node = row["node"]
                    bind(self._node_action(parent, node).setText, row, {}, CATALOG[node].spec.title)

        populate(self.bar, rows)
        return bindings
