"""Exercise the authored catalog and menus through the normal application entry points."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication

from camtrack import ui_profile
from camtrack.i18n import Message, tr
from camtrack.interface import apply_language
from camtrack.live_ui_profile import LiveUiProfile
from camtrack.node_catalog import CATALOG
from camtrack.node_graph import Graph, Link, Node, save_graph
from camtrack.project import ShotProject
from camtrack.workflow_window import WorkflowWindow

from qt_test_helpers import close_test_window


class UiProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.profile_path = self.root / "profile.json"
        self.addCleanup(apply_language, self.app, self.app.property("splatsLanguage") or "ru")
        setting = patch.object(ui_profile, "PROFILE_PATH", self.profile_path)
        setting.start()
        self.addCleanup(setting.stop)
        self.addCleanup(self.refresh_profile)
        self.refresh_profile()

    @staticmethod
    def refresh_profile():
        ui_profile.set_live_profile(None)
        ui_profile._bundled_profile.cache_clear()

    def test_catalog_defaults_and_display_order_preserve_saved_node_values(self):
        old = Graph((Node("old", "build_splats", 0, 0),)).as_dict()
        profile = {"version": 1, "nodes": {"build_splats": {
            "title": {"ru": "Сплаты для проверки", "en": "Review Splats"},
            "group": "Трекинг",
            "order": -5,
            "inputs": {"camera": {"en": "Solved views"}},
            "parameters": {
                "preset": {"default": "detailed", "choices": [
                    {"value": "detailed", "label": {"en": "Quality"}},
                    {"value": "preview"}, {"value": "custom"},
                ]},
                "steps": {"default": 2300, "label": {"en": "Iterations"}},
            },
            "parameter_order": ["steps", "preset"],
        }}}
        ui_profile.save_profile(self.profile_path, profile)
        self.refresh_profile()
        apply_language(self.app, "en")
        spec = CATALOG["build_splats"].spec
        self.assertEqual(tr(spec.title), "Review Splats")
        self.assertEqual(tr(spec.inputs[0].label), "Solved views")
        steps, preset = spec.parameters[:2]
        self.assertEqual((steps.key, tr(steps.label), preset.key), ("steps", "Iterations", "preset"))
        self.assertEqual([(tr(label), value) for label, value in preset.choices][0], ("Quality", "detailed"))
        self.assertEqual(Node("new", "build_splats", 0, 0).params["steps"], 2300)
        restored = Graph.from_dict(old).node("old")
        self.assertEqual((restored.params["steps"], restored.params["preset"]), (1500, "custom"))
        kinds = list(CATALOG)
        self.assertLess(kinds.index("build_splats"), kinds.index("solve_camera"))

    def test_menu_can_add_a_node_and_move_or_alias_a_live_command(self):
        rows = ui_profile.default_menu()
        file = rows[0]
        file["children"].insert(0, file["children"].pop(3))
        rows.insert(1, {"id": "custom.review", "type": "menu", "label": {"ru": "Проверка", "en": "Review"},
                         "children": [
                             {"id": "custom.graphite", "type": "command", "command": "settings.theme.graphite"},
                             {"id": "custom.source", "type": "node", "node": "footage",
                              "label": {"ru": "Добавить футаж", "en": "Add Footage Source"}},
                         ]})
        profile = {"version": 1, "menu": rows, "texts": {"Сохранить проект": {"en": "Save the Shot"}}}
        ui_profile.save_profile(self.profile_path, profile)
        self.refresh_profile()
        settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        settings.setValue("language", "en")
        with patch("camtrack.node_module_menu.modules_directory", return_value=self.root / "modules"):
            window = WorkflowWindow(settings=settings)
        self.addCleanup(close_test_window, window)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        project = ShotProject(self.root / "shot", {
            "version": 1, "title": "Menu test", "fps": "24", "image_size": [48, 32], "frames": [],
        })
        project.directory.mkdir()
        project.save()
        window.open_project(project)
        menus = window.menuBar().actions()
        self.assertEqual([action.text() for action in menus][:3], ["File", "Review", "Edit"])
        self.assertIs(window.file_menu.actions()[0], window.save_action)
        self.assertEqual(window.save_action.text(), "Save the Shot")
        graphite, add = menus[1].menu().actions()
        graphite.trigger()
        self.assertEqual(window.preferences.theme, "graphite")
        add.trigger()
        self.assertEqual([node.kind for node in window.node_editor.graph.nodes], ["footage"])
        window._change_language("ru")
        self.assertEqual((menus[1].text(), add.text()), ("Проверка", "Добавить футаж"))

    def test_live_profile_updates_open_window_without_editing_the_graph(self):
        settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        settings.setValue("language", "en")
        live_path = self.root / "user" / "ui-profile.json"
        with patch("camtrack.node_module_menu.modules_directory", return_value=self.root / "modules"):
            window = WorkflowWindow(settings=settings)
        self.addCleanup(close_test_window, window)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        watcher = LiveUiProfile(window, path=live_path)
        self.addCleanup(watcher._timer.stop)
        watcher.changed.connect(window.refresh_interface_profile)
        changes = QSignalSpy(watcher.changed)

        project = ShotProject(self.root / "shot", {
            "version": 1, "title": "Open shot", "fps": "24", "image_size": [48, 32], "frames": [],
        })
        project.directory.mkdir()
        project.save()
        graph = Graph((Node("camera", "solve_camera", 0, 0),
                       Node("splats", "build_splats", 350, 0, params={"steps": 1800})),
                      (Link("camera", "camera", "splats", "camera"),))
        save_graph(project, graph, workflow=True)
        self.assertTrue(window.open_project(project))
        editor = window.node_editor
        editor.canvas.select_node("splats")
        before = editor.graph
        zoom = editor.canvas.transform()
        save = window.save_action
        open_caption = window.open_button.text()
        menus = ui_profile.default_menu()
        menus[0]["label"]["en"] = "Live project"
        menus[0]["children"].insert(0, {"id": "live.save", "type": "command", "command": "file.save",
                                          "label": {"en": "Live save"}})
        profile = {"version": 1, "menu": menus, "nodes": {"build_splats": {
            "title": {"en": "Live splats"}, "parameter_order": ["steps"],
            "parameters": {"steps": {"label": {"en": "Live iterations"}, "default": 2300}},
        }}, "texts": {"Открыть проект": {"en": "Open live project"}}}
        ui_profile.save_profile(live_path, profile)
        self.assertTrue(changes.wait(2500))
        self.assertEqual(window.menuBar().actions()[0].text(), "Live project")
        self.assertEqual(window.file_menu.actions()[0].text(), "Live save")
        self.assertIs(window.file_menu.actions()[0], save)
        self.assertEqual(window.open_button.text(), "Open live project")
        self.assertEqual(tr(editor.canvas._cards["splats"].spec.title), "Live splats")
        self.assertEqual(next(iter(editor.properties.controls)), "steps")
        _, caption, control = editor.properties.controls["steps"]
        self.assertEqual((caption.text(), control.value()), ("Live iterations", 1800))
        self.assertEqual(Node("new", "build_splats", 0, 0).params["steps"], 2300)
        self.assertIs(editor.graph, before)
        self.assertIs(window.project, project)
        self.assertEqual(editor.canvas.selected_id, "splats")
        self.assertEqual(editor.canvas.transform(), zoom)

        live_path.write_text('{"version":1,"menu":false}', encoding="utf-8")
        with self.assertLogs("camtrack.live_ui_profile", level="WARNING"):
            watcher._check()
        self.assertEqual(changes.count(), 1)
        self.assertEqual(window.menuBar().actions()[0].text(), "Live project")

        live_path.unlink()
        self.assertTrue(changes.wait(2500))
        self.assertEqual(window.menuBar().actions()[0].text(), "File")
        self.assertIs(window.save_action, save)
        self.assertIn(save, window.file_menu.actions())
        self.assertEqual(window.open_button.text(), open_caption)
        self.assertIs(editor.graph, before)

    def test_invalid_values_do_not_replace_the_last_profile(self):
        source = "Глубина готова · кадры {0}–{1}"
        valid = {"version": 1, "texts": {source: {"en": "Depth · {0}–{1}"}}}
        ui_profile.save_profile(self.profile_path, valid)
        self.refresh_profile()
        apply_language(self.app, "en")
        self.assertEqual(Message(source, 2, 10), "Depth · 2–10")
        before = self.profile_path.read_bytes()
        invalid = deepcopy(valid)
        invalid["texts"][source]["en"] = "Depth · {0}"
        with self.assertRaises(ValueError):
            ui_profile.save_profile(self.profile_path, invalid)
        self.assertEqual(self.profile_path.read_bytes(), before)
        invalid = {"version": 1, "nodes": {"build_splats": {"parameters": {"preset": {"default": "unknown"}}}}}
        with self.assertRaises(ValueError):
            ui_profile.save_profile(self.profile_path, invalid)
        self.assertEqual(self.profile_path.read_bytes(), before)
