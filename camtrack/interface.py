"""Per-user preferences and live translation of the Qt interface."""

from functools import partial

from PySide6.QtCore import QLibraryInfo, QLocale, QSettings, Qt, QTranslator
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractSpinBox, QApplication, QComboBox, QLabel, QMenu, QStackedWidget, QTabBar, QWidget,
)

from .i18n import LANGUAGES, set_language
from .theme import THEMES
from .translations import ENGLISH


class ToolPanels(QStackedWidget):
    """Inspector pages with a tab bar that can span the entire workspace."""

    def __init__(self):
        super().__init__()
        self.bar = QTabBar(objectName="toolTabs")
        self.bar.setExpanding(False)
        self.bar.setUsesScrollButtons(True)
        self.bar.currentChanged.connect(self.setCurrentIndex)
        self.currentChanged.connect(self.bar.setCurrentIndex)

    def addTab(self, widget, title):
        self.addWidget(widget)
        self.bar.addTab(title)

    def tabText(self, index):
        return self.bar.tabText(index)


class InterfacePreferences:
    def __init__(self, store: QSettings | None = None):
        # Keep the preference file used by earlier releases when the display name changes.
        self.store = store if store is not None else QSettings(
            QSettings.Format.IniFormat, QSettings.Scope.UserScope, "Splats Tracker", "interface"
        )
        language = self.store.value("language", "ru")
        theme = self.store.value("theme", "dark")
        graph_layout = self.store.value("graph_layout", "horizontal")
        self.language = language if language in LANGUAGES else "ru"
        self.theme = theme if isinstance(theme, str) and theme in THEMES else "dark"
        self.graph_layout = "vertical" if graph_layout == "vertical" else "horizontal"

    def flag(self, key: str) -> bool:
        return self.store.value(key, False, type=bool)

    def save(self, key: str, value: str | bool) -> None:
        self.store.setValue(key, value)
        self.store.sync()


class _RussianQtTranslator(QTranslator):
    """Qt's Russian catalog omits the mnemonic forms used by its file picker."""

    def translate(self, context, source, disambiguation=None, n=-1):
        if context == "QFileDialog":
            caption = {"&Look in:": "&Папка:", "Files of &type:": "&Тип файлов:"}.get(source)
            if caption:
                return caption
        return super().translate(context, source, disambiguation, n) or None


def apply_language(app: QApplication, language: str) -> QLocale:
    set_language(language)
    locale = QLocale("ru_RU" if language == "ru" else "en_US")
    QLocale.setDefault(locale)
    if app.property("splatsLanguage") == language:
        return locale
    app.setProperty("splatsLanguage", language)
    # Windows uses its own UI language for native file dialogs.
    system = QLocale.system()
    preferred = system.uiLanguages()
    shell_language = QLocale(preferred[0]).language() if preferred else system.language()
    app.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, shell_language != locale.language())
    previous = app.findChild(QTranslator, "splatsQtTranslation")
    if previous is not None:
        app.removeTranslator(previous)
        previous.setObjectName("")
        previous.deleteLater()
    if language == "ru":
        translator = _RussianQtTranslator(app)
        translator.setObjectName("splatsQtTranslation")
        directory = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        if translator.load("qtbase_ru", directory):
            app.installTranslator(translator)
    return locale


def static_text_bindings(window: QWidget) -> list:
    """Capture the designer copy once, before the first shot adds any user content."""
    bindings = []

    def bind(source, setter):
        if source in ENGLISH:
            bindings.append((setter, source))

    def dynamic_catalog(item):
        while item is not None:
            if item.property("dynamicNodeCatalog"):
                return True
            item = item.parent()
        return False

    for widget in window.findChildren(QWidget):
        if dynamic_catalog(widget):
            continue
        bind(widget.toolTip(), widget.setToolTip)
        accessible = widget.accessibleName()
        if isinstance(widget.parentWidget(), QTabBar):
            accessible = {"Scroll Left": "Прокрутить влево", "Scroll Right": "Прокрутить вправо"}.get(accessible, accessible)
        bind(accessible, widget.setAccessibleName)
        if isinstance(widget, (QLabel, QAbstractButton)):
            bind(widget.text(), widget.setText)
        elif isinstance(widget, QAbstractSpinBox):
            bind(widget.specialValueText(), widget.setSpecialValueText)
        elif isinstance(widget, QComboBox):
            for index in range(widget.count()):
                bind(widget.itemText(index), partial(widget.setItemText, index))
        elif isinstance(widget, QTabBar):
            for index in range(widget.count()):
                bind(widget.tabText(index), partial(widget.setTabText, index))
        elif isinstance(widget, QMenu):
            bind(widget.title(), widget.setTitle)
    for action in window.findChildren(QAction):
        if action.menu() is None and not dynamic_catalog(action):
            bind(action.text(), action.setText)
    return bindings
