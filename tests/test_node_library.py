"""The library shares the graph workspace's add, undo and catalog updates."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QEvent, QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from qt_test_helpers import close_test_window

from camtrack.node_catalog import CATALOG
from camtrack.project import create_project
from camtrack.workflow_window import WorkflowWindow


class NodeLibraryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        project = create_project(self.directory, "Library shot")
        settings = QSettings(str(self.directory / "settings.ini"), QSettings.Format.IniFormat)
        with patch("camtrack.node_module_menu.modules_directory", return_value=self.directory / "modules"):
            self.window = WorkflowWindow(settings=settings)
        self.installed_kinds = []
        self.addCleanup(self._close)
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.resize(1240, 760)
        self.window.show()
        self.window.open_project(project)
        self.editor = self.window.node_editor
        self.library = self.editor.node_library
        self.app.processEvents()

    def _close(self):
        close_test_window(self.window)
        self.window.deleteLater()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        for kind in self.installed_kinds:
            CATALOG.unregister(kind)

    def _group(self, key):
        role = Qt.ItemDataRole.UserRole
        return next(self.library.topLevelItem(index) for index in range(self.library.topLevelItemCount())
                    if self.library.topLevelItem(index).data(0, role) == key)

    def _leaf(self, kind):
        definition = CATALOG[kind]
        group = self._group(definition.spec.group)
        if definition.family:
            group = next(group.child(i) for i in range(group.childCount())
                         if group.child(i).data(0, Qt.ItemDataRole.UserRole) == definition.family)
        return next(group.child(index) for index in range(group.childCount())
                    if group.child(index).data(0, Qt.ItemDataRole.UserRole) == kind)

    def test_toggle_and_category_expansion_in_resized_workspace(self):
        toggle, canvas = self.editor.library_toggle, self.editor.canvas
        self.assertTrue(self.library.isHidden())
        self.assertFalse(toggle.icon().isNull())
        self.assertEqual(toggle.accessibleName(), "Библиотека нод")
        self.assertGreater(toggle.x(), self.editor.add.x())
        wider = canvas.width()
        toggle.click()
        self.app.processEvents()
        self.assertTrue(self.library.isVisible())
        self.assertEqual(toggle.toolTip(), "Скрыть библиотеку нод")
        self.assertLess(canvas.width(), wider)
        self.assertLess(self.library.mapToGlobal(QPoint()).x(), canvas.mapToGlobal(QPoint()).x())
        self.assertEqual(self.library.mapToGlobal(QPoint()).y(), canvas.mapToGlobal(QPoint()).y())

        group = self._group("Источники")
        self.library.setCurrentItem(group)
        self.library.setFocus()
        self.assertFalse(group.isExpanded())
        QTest.keyClick(self.library, Qt.Key.Key_Right)
        self.assertTrue(group.isExpanded())
        QTest.keyClick(self.library, Qt.Key.Key_Left)
        self.assertFalse(group.isExpanded())
        group.setExpanded(True)
        self.window.resize(self.window.minimumSize())
        self.app.processEvents()
        self.assertGreater(self.library.width(), 0)
        self.assertGreater(canvas.width(), 160)
        toggle.click()
        self.app.processEvents()
        self.assertTrue(self.library.isHidden())
        self.assertEqual(toggle.toolTip(), "Показать библиотеку нод")
        toggle.click()
        self.app.processEvents()
        self.assertTrue(group.isExpanded())

    def test_double_click_and_enter_add_using_graph_autowire(self):
        self.editor.library_toggle.click()
        self.app.processEvents()
        footage = self._leaf("footage")
        footage.parent().setExpanded(True)
        self.library.scrollToItem(footage)
        self.app.processEvents()
        where = self.library.visualItemRect(footage).center()
        viewport = self.library.viewport()
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=where)
        self.assertFalse(self.editor.graph.nodes)
        QTest.mouseDClick(viewport, Qt.MouseButton.LeftButton, pos=where)
        (source,) = self.editor.graph.nodes
        self.assertEqual(source.kind, "footage")
        depth = self._leaf("depth")
        depth.parent().setExpanded(True)
        self.library.setCurrentItem(depth)
        self.library.setFocus()
        QTest.keyClick(self.library, Qt.Key.Key_Return)
        self.assertEqual(len(self.editor.graph.nodes), 2)
        added = self.editor.graph.node(self.editor.canvas.selected_id)
        self.assertEqual(added.kind, "depth")
        self.assertEqual(self.editor.graph.source(added.id, "image").source, source.id)
        self.window.undo_action.trigger()
        self.assertEqual(self.editor.graph.nodes, (source,))
        self.assertFalse(self.editor.graph.links)

    def test_catalog_install_and_live_language_keep_tree_state(self):
        self.editor.library_toggle.click()
        original = self._leaf("footage")
        original.parent().setExpanded(True)
        self.library.setCurrentItem(original)
        self.window._change_language("en")
        translated = self._leaf("footage")
        self.assertEqual(translated.parent().text(0), "Sources")
        self.assertEqual(translated.text(0), "Footage")
        self.assertTrue(translated.parent().isExpanded())
        self.assertIs(self.library.currentItem(), translated)
        self.assertEqual(self.editor.library_toggle.toolTip(), "Hide node library")
        self.assertEqual(self.library.accessibleName(), "Node library")

        modules = self.window._node_module_menu
        kind = "library_test_alpha"
        installed = modules.modules.create(kind, "Library alpha test", "matte")
        self.installed_kinds.append(kind)
        modules._installed(installed)
        custom = self._leaf(kind)
        self.assertEqual(custom.parent().text(0), "Custom nodes")
        self.assertEqual(custom.text(0), "Library alpha test")
        self.assertEqual(self.library.currentItem().text(0), "Footage")
        self.assertTrue(self._group("Источники").isExpanded())
        custom.parent().setExpanded(True)
        self.library.setCurrentItem(custom)
        self.library.setFocus()
        QTest.keyClick(self.library, Qt.Key.Key_Return)
        self.assertEqual(self.editor.graph.node(self.editor.canvas.selected_id).kind, kind)

    def test_search_both_languages_family_and_historical_names(self):
        self.editor.library_toggle.click()
        footage = self._leaf("footage")
        footage.parent().setExpanded(True)
        self.library.setCurrentItem(footage)
        search = self.library.search
        search.setText("Union")
        self.assertIs(self.library.currentItem(), self._leaf("combine_mattes"))
        QTest.keyClick(search, Qt.Key.Key_Return)
        self.assertEqual(len(self.editor.graph.nodes), 1)
        self.assertEqual(self.editor.graph.nodes[-1].kind, "combine_mattes")
        search.setText("экспорт глубины")
        self.assertFalse(self._leaf("exr_depth").isHidden())
        self.assertTrue(self._leaf("exr_depth").parent().isExpanded())
        self.assertTrue(self._leaf("png").isHidden())
        search.setText("export_plates")
        self.assertIs(self.library.currentItem(), self._leaf("export_plates"))
        search.clear()
        self.assertIs(self.library.currentItem(), footage)
        self.assertTrue(footage.parent().isExpanded())
        self.assertFalse(self._leaf("png").parent().isExpanded())

        self.window._change_language("en")
        self.assertEqual(search.placeholderText(), "Search nodes")
        search.setText("футаж")
        self.assertFalse(self._leaf("footage").isHidden())
        search.setText("no such node 92413")
        before = self.editor.graph
        QTest.keyClick(search, Qt.Key.Key_Return)
        self.assertEqual(self.editor.graph, before)

    def test_add_popup_search_and_custom_module_after_install(self):
        modules = self.window._node_module_menu
        kind = "my_external_step"
        installed = modules.modules.create(kind, "Custom luminosity", "image")
        self.installed_kinds.append(kind)
        modules._installed(installed)
        menu = self.editor.add.menu()
        menu.popup(self.editor.add.mapToGlobal(QPoint(0, self.editor.add.height())))
        self.app.processEvents()
        search = menu.findChild(QLineEdit, "nodeSearch")
        QTest.keyClicks(search, "luminosity")
        self.assertEqual([a.data() for a in menu.actions() if a.isVisible() and a.data()], [kind])
        QTest.keyClick(search, Qt.Key.Key_Return)
        self.assertFalse(menu.isVisible())
        self.assertEqual(self.editor.graph.nodes[-1].kind, kind)
        menu.popup(self.editor.add.mapToGlobal(QPoint(0, self.editor.add.height())))
        self.app.processEvents()
        self.assertEqual(search.text(), "")
        self.assertTrue(any(a.menu() and a.isVisible() for a in menu.actions()))
        menu.close()
