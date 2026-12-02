"""Menu actions for authoring and installing local node modules."""

from pathlib import Path

from PySide6.QtCore import QStandardPaths, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QLabel, QLineEdit, QVBoxLayout,
)

from .i18n import Message, error_text, render_text, tr
from .node_modules import NodeModules, TEMPLATE_PORTS
from .ui_menus import identify_command, identify_menu


def modules_directory():
    data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    return Path(data) / "ARS_Track" / "node-modules"


class NewNodeModule(QDialog):
    def __init__(self, parent, modules):
        super().__init__(parent)
        self.modules = modules
        self.created = None
        self.setWindowTitle(tr("Создать модуль ноды"))
        column = QVBoxLayout(self)
        form = QFormLayout()
        self.title = QLineEdit(tr("Моя нода"))
        self.kind = QLineEdit("custom_node")
        self.kind.setMaxLength(64)
        self.media = QComboBox()
        for key, name in TEMPLATE_PORTS.items():
            self.media.addItem(tr(name), key)
        self.media.setCurrentIndex(self.media.findData("matte"))
        form.addRow(tr("Название ноды"), self.title)
        form.addRow(tr("Идентификатор модуля"), self.kind)
        form.addRow(tr("Тип входа и выхода"), self.media)
        column.addLayout(form)
        self.issue = QLabel(objectName="warning", wordWrap=True)
        self.issue.hide()
        column.addWidget(self.issue)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.addButton(tr("Создать"), QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self._create)
        buttons.rejected.connect(self.reject)
        column.addWidget(buttons)

    def _create(self):
        try:
            self.created = self.modules.create(self.kind.text().strip(), self.title.text(), self.media.currentData())
        except (OSError, ValueError) as exc:
            self.issue.setText(render_text(error_text(exc)))
            self.issue.show()
        else:
            self.accept()


class NodeModuleMenu:
    def __init__(self, window):
        self.window = window
        self.modules = NodeModules(modules_directory())
        self.startup_problems = self.modules.load_installed()

    def add_actions(self):
        menu = identify_menu(self.window.menuBar().addMenu("Ноды"), "nodes")
        identify_command(menu.addAction("Создать модуль ноды…", self._create), "nodes.create")
        identify_command(menu.addAction("Установить модуль ноды…", self._install), "nodes.install")
        identify_command(menu.addAction("Открыть папку модулей", self._open_folder), "nodes.folder")
        for error in self.startup_problems:
            self.window._message(error)

    def _create(self):
        if self.window.threads:
            return
        dialog = NewNodeModule(self.window, self.modules)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._installed(dialog.created)

    def _install(self):
        if self.window.threads:
            return
        file, _ = QFileDialog.getOpenFileName(self.window, tr("Установить модуль ноды"),
                                               str(self.modules.directory), tr("Модули Python (*.py)"))
        if file:
            try:
                installed = self.modules.copy_module(file)
            except (OSError, ValueError) as exc:
                self.window._problem(error_text(exc))
            else:
                self._installed(installed)

    def _installed(self, installed):
        editor = self.window.node_editor
        editor.reload_catalog()
        if editor.project is not None and editor._load_error is not None:
            editor.set_project(editor.project, editor.project.data.get("workspace"))
            self.window._refresh()
            self.window._show_frame(self.window.slider.value())
        self.window._message(Message("Модуль установлен · {0} · {1}", installed.definition.spec.title, installed.path))

    def _open_folder(self):
        try:
            self.modules.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.window._problem(error_text(exc))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.modules.directory)))
