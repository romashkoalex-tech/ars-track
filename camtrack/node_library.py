"""Search the live node catalog from the Add menu, a loose port or the library tree."""

from dataclasses import dataclass
from html import escape
import re

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLineEdit, QTreeWidget, QTreeWidgetItem, QWidgetAction

from .i18n import caption as localized_caption, tr
from .node_catalog import CATALOG
from .theme import theme_colors
from .ui_icons import icon


_KEY = Qt.ItemDataRole.UserRole
_SEARCH = "Поиск нод"
_EMPTY = "Ноды не найдены"


def _words(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


@dataclass(frozen=True)
class _Entry:
    kind: str
    group: str
    family: str
    title: str
    glyph: str
    terms: str


def _entries(accepts=None):
    for kind, definition in CATALOG.items():
        if accepts is not None and not accepts(kind):
            continue
        spec = definition.spec
        title = definition.preset or spec.title
        labels = [kind, spec.title, spec.group, definition.family, title]
        if definition.output:
            labels.append("Экспорт")
        if kind == "combine_mattes":
            for parameter in spec.parameters:
                if parameter.key == "operation":
                    for caption, value in parameter.choices:
                        labels.extend((caption, value))
        text = " ".join(word for label in labels for word in (label, localized_caption(label, "ru"),
                                                              localized_caption(label, "en")))
        yield _Entry(kind, spec.group, definition.family, title, spec.icon, _words(text))


class _SearchField(QLineEdit):
    stepped = Signal(int)

    def __init__(self, parent):
        super().__init__(parent, objectName="nodeSearch")
        self.setClearButtonEnabled(True)
        self.setPlaceholderText(tr(_SEARCH))
        self.setAccessibleName(tr(_SEARCH))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.stepped.emit(-1 if event.key() == Qt.Key.Key_Up else 1)
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.returnPressed.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def eventFilter(self, watched, event):
        # A Qt popup can retain keyboard focus after highlighting an action with the mouse.
        if event.type() == QEvent.Type.KeyPress and not self.hasFocus():
            key = event.key()
            modifiers = event.modifiers() & ~Qt.KeyboardModifier.ShiftModifier
            if not modifiers and ((event.text() and event.text().isprintable()) or key == Qt.Key.Key_Backspace):
                self.setFocus()
                self.keyPressEvent(event)
                return True
        return super().eventFilter(watched, event)


def populate_node_menu(menu, add, *, grouped=True, accepts=None):
    """Browse grouped actions or filter a flat list by a translated name or module ID."""
    menu.setProperty("dynamicNodeCatalog", True)
    search = _SearchField(menu)
    search.setMinimumWidth(205)
    field = QWidgetAction(menu)
    field.setDefaultWidget(search)
    menu.addAction(field)
    menu.installEventFilter(search)
    captions = [(search.setPlaceholderText, _SEARCH), (search.setAccessibleName, _SEARCH)]
    groups = {}
    families = {}
    results = []
    browse = []
    inserted = set()
    icons = {}
    color = theme_colors()["strong"]

    for entry in _entries(accepts):
        parent = menu
        if grouped:
            if entry.group not in groups:
                groups[entry.group] = menu.addMenu(tr(entry.group))
                browse.append(groups[entry.group].menuAction())
                captions.append((groups[entry.group].setTitle, entry.group))
            parent = groups[entry.group]
        if entry.family:
            family_key = entry.group, entry.family
            if family_key not in families:
                families[family_key] = parent.addMenu(tr(entry.family))
                captions.append((families[family_key].setTitle, entry.family))
                if parent is menu:
                    browse.append(families[family_key].menuAction())
            parent = families[family_key]
        if entry.glyph not in icons:
            icons[entry.glyph] = icon(entry.glyph, 15, color)
        action = parent.addAction(icons[entry.glyph], tr(entry.title))
        action.setData(entry.kind)
        action.triggered.connect(lambda _checked=False, kind=entry.kind: add(kind))
        captions.append((action.setText, entry.title))
        if parent is menu:
            browse.append(action)
        results.append((action, entry, parent is menu))
    empty = menu.addAction(tr(_EMPTY))
    empty.setEnabled(False)
    captions.append((empty.setText, _EMPTY))

    def filtered(text):
        tokens = _words(text).split()
        for action in browse:
            action.setVisible(not tokens)
        shown = []
        for action, entry, at_root in results:
            matches = bool(tokens) and all(token in entry.terms for token in tokens)
            if matches:
                shown.append(action)
            if at_root:
                action.setVisible(not tokens or matches)
            elif matches and action not in inserted:
                menu.insertAction(empty, action)
                inserted.add(action)
            elif not matches and action in inserted:
                menu.removeAction(action)
                inserted.remove(action)
        empty.setVisible(not (shown if tokens else browse))
        if tokens:
            menu.setActiveAction(shown[0] if shown else None)

    def direct_choices():
        return [a for a in menu.actions() if a.data() and a.isVisible()]

    def step(delta):
        if not _words(search.text()):
            menu.setFocus()
        choices = direct_choices() if _words(search.text()) else [a for a in browse if a.isVisible()]
        if choices:
            active = menu.activeAction()
            index = (choices.index(active) + delta) % len(choices) if active in choices else (0 if delta > 0 else -1)
            menu.setActiveAction(choices[index])

    def activate():
        choices = direct_choices() if _words(search.text()) else []
        if choices:
            active = menu.activeAction()
            action = active if active in choices else choices[0]
            # QWidgetAction is focused while typing, so close the complete menu chain explicitly.
            popup = menu
            while popup is not None:
                popup.close()
                parent = popup.parentWidget()
                popup = parent if parent is not None and parent.inherits("QMenu") else None
            action.trigger()
        elif browse and not _words(search.text()):
            step(1)

    def opening():
        nonlocal color
        if (current := theme_colors()["strong"]) != color:
            color = current
            icons.update((glyph, icon(glyph, 15, color)) for glyph in icons)
            for action, entry, _ in results:
                action.setIcon(icons[entry.glyph])
        search.clear()
        QTimer.singleShot(0, search, lambda: search.setFocus() if menu.isVisible() else None)

    filtered("")
    search.textChanged.connect(filtered)
    search.stepped.connect(step)
    search.returnPressed.connect(activate)
    menu.aboutToShow.connect(opening)
    return captions


class NodeLibrary(QTreeWidget):
    add_requested = Signal(str)

    def __init__(self):
        super().__init__(objectName="nodeLibrary")
        self.setProperty("dynamicNodeCatalog", True)
        self.setHeaderLabel("")
        self.header().setSectionsClickable(False)
        self.search = _SearchField(self.header().viewport())
        bar = QHBoxLayout(self.header().viewport())
        bar.setContentsMargins(4, 2, 4, 3)
        bar.addWidget(self.search)
        self.header().setFixedHeight(self.search.sizeHint().height() + 6)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setIconSize(QSize(15, 15))
        self.setIndentation(16)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(150)
        self.setMaximumWidth(340)
        self.setUniformRowHeights(True)
        self.setStyleSheet("QTreeWidget#nodeLibrary::item { min-height: 24px; }")
        self._branches = {}
        self._leaves = {}
        self._unfiltered = None
        self.search.textChanged.connect(self._filter)
        self.search.stepped.connect(self._step)
        self.search.returnPressed.connect(self._activate_search)
        self.itemActivated.connect(self._activate)
        self.refresh_appearance()

    def _expanded(self):
        return {key for key, item in self._branches.items() if item.isExpanded()}

    def refresh_appearance(self):
        self.setAccessibleName(tr("Библиотека нод"))
        self.search.setPlaceholderText(tr(_SEARCH))
        self.search.setAccessibleName(tr(_SEARCH))
        expanded = self._expanded()
        current = self.currentItem()
        selected = current.data(0, _KEY) if current is not None else None
        scroll = self.verticalScrollBar().value()
        self.clear()
        self._branches.clear()
        self._leaves.clear()
        chosen = None
        font = self.font()
        font.setWeight(QFont.Weight.DemiBold)
        hint = escape(tr("Двойной щелчок или Enter добавляет ноду."))
        for entry in _entries():
            parent = self
            path = ()
            for category in (entry.group, entry.family):
                if not category:
                    continue
                path = (*path, category)
                if path not in self._branches:
                    item = self._branches[path] = QTreeWidgetItem(parent, [tr(category)])
                    item.setData(0, _KEY, category)
                    item.setFont(0, font)
                    item.setExpanded(path in expanded)
                    if category == selected:
                        chosen = item
                parent = self._branches[path]
            title = tr(entry.title)
            item = QTreeWidgetItem(parent, [title])
            item.setData(0, _KEY, entry.kind)
            item.setIcon(0, icon(entry.glyph, 15))
            item.setToolTip(0, f"<qt>{escape(title)}<br>{hint}</qt>")
            self._leaves[entry.kind] = item, entry.terms
            if entry.kind == selected:
                chosen = item
        if chosen is not None:
            self.setCurrentItem(chosen)
        self._empty = QTreeWidgetItem(self, [tr(_EMPTY)])
        self._empty.setFlags(Qt.ItemFlag.NoItemFlags)
        self._filter(self.search.text())
        self.verticalScrollBar().setValue(scroll)

    def _filter(self, text):
        tokens = _words(text).split()
        if tokens and self._unfiltered is None:
            current = self.currentItem()
            self._unfiltered = self._expanded(), current.data(0, _KEY) if current is not None else None
        matches = []
        for item, terms in self._leaves.values():
            visible = all(token in terms for token in tokens)
            item.setHidden(not visible)
            if visible:
                matches.append(item)
        for path, item in reversed(self._branches.items()):
            visible = any(not item.child(i).isHidden() for i in range(item.childCount()))
            item.setHidden(not visible)
            if tokens:
                item.setExpanded(visible)
            elif self._unfiltered is not None:
                item.setExpanded(path in self._unfiltered[0])
        self._empty.setHidden(bool(matches))
        if tokens and matches and self.currentItem() not in matches:
            self.setCurrentItem(matches[0])
        if not tokens and self._unfiltered is not None:
            _, original = self._unfiltered
            self._unfiltered = None
            all_items = [*self._branches.values(), *(i for i, _ in self._leaves.values())]
            self.setCurrentItem(next((i for i in all_items if i.data(0, _KEY) == original), None))

    def _step(self, delta):
        matches = [item for item, _ in self._leaves.values() if not item.isHidden()]
        if matches:
            current = self.currentItem()
            i = (matches.index(current) + delta) % len(matches) if current in matches else (0 if delta > 0 else -1)
            item = matches[i]
            self.setCurrentItem(item)
            self.scrollToItem(item)

    def _activate_search(self):
        current = self.currentItem()
        if current is not None and not current.isHidden():
            self._activate(current, 0)

    def _activate(self, item, _column):
        if item.childCount() == 0 and item is not self._empty and not item.isHidden():
            self.add_requested.emit(item.data(0, _KEY))
