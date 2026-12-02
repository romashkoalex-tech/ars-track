"""Exercise language changes on Qt surfaces created before and after opening a shot."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QLocale, QSettings, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog

from camtrack.graph_shot import edit_project
from camtrack.graph_types import Clip, Context
from camtrack.i18n import Message
from camtrack.interface import apply_language
from camtrack.matte import ObjectMatte, save_mattes
from camtrack.new_project import NewProjectDialog
from camtrack.node_catalog import CATALOG
from camtrack.node_graph import Graph, Link, Node, save_graph
from camtrack.node_module_menu import NewNodeModule
from camtrack.workflow_window import WorkflowWindow
from qt_test_helpers import close_test_window
from test_scene_settings import sample_shot


class UiLocalizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        settings = QSettings(str(self.root / "prefs.ini"), QSettings.Format.IniFormat)
        settings.setValue("language", "en")
        apply_language(self.app, "en")
        self.addCleanup(apply_language, self.app, "ru")
        with patch("camtrack.node_module_menu.modules_directory", return_value=self.root / "modules"):
            self.window = WorkflowWindow(settings=settings)
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.show()
        self.addCleanup(close_test_window, self.window)
        self.editor = self.window.node_editor

    def wait_for(self, condition):
        end = time.monotonic() + 8
        while time.monotonic() < end:
            self.app.processEvents()
            if condition():
                return
            time.sleep(.005)
        self.fail(self.editor.preview_note.text() or self.window.status.text())

    def open_graph(self, graph, *, prepare=None):
        shot_dir = self.root / "shot"
        shot_dir.mkdir()
        project, _, _ = sample_shot(shot_dir)
        project.data["title"] = "Сетка"
        project.save()
        if prepare is not None:
            prepare(project)
        save_graph(project, graph, workflow=True)
        self.window.open_project(project)

    def test_cached_camera_notice_and_lazy_3d_controls_follow_language(self):
        graph = Graph((Node("media", "footage", 0, 0, name="Камера"), Node("solve", "solve_camera", 220, 0)),
                      (Link("media", "image", "solve", "image"),))
        self.open_graph(graph)
        editor = self.editor
        editor.canvas.select_node("solve")
        editor._choose_shot_layout("split_scene")
        scene = editor._preview_3d
        self.wait_for(lambda: "Run the “Solve camera” node first." in editor.preview_note.text())
        for language in ("en", "ru", "en"):
            with self.subTest(language=language):
                self.window._change_language(language)
                english = language == "en"
                self.assertEqual(editor.preview_note.text(), "Run the “Solve camera” node first." if english
                                 else "Сначала выполните ноду «Рассчитать камеру».")
                self.assertEqual(scene.mode_combo.itemText(0), "Tracking points" if english else "Точки трекинга")
                self.assertEqual(scene.mode_combo.itemText(1), "Gaussian splats" if english else "Гауссовы сплаты")
                self.assertEqual(scene.reset_button.text(), "Reset view" if english else "Исходный вид")
                self.assertEqual(scene.reset_button.toolTip(), "Reset the viewing angle (Home)" if english
                                 else "Вернуться к исходному ракурсу (Home)")
                for view, canvas in ((editor.plate, editor.plate), (scene, scene.canvas)):
                    menu = view.layout_menu
                    self.assertIs(canvas.layout_button.parentWidget(), canvas.navigation)
                    self.assertIs(canvas.layout_button.menu(), menu)
                    self.assertNotIn(menu.menuAction(), view.display_menu.actions())
                    self.assertEqual(menu.title(), "Viewport layout" if english else "Раскладка вьюпортов")
                    self.assertEqual(canvas.layout_button.accessibleName(), menu.title())
                    selected = next(action for action in menu.actions() if action.isChecked())
                    self.assertEqual(selected.text(), "Shot + 3D" if english else "Шот + 3D")
                    self.assertTrue(canvas.layout_button.toolTip().endswith(selected.text()))
                for canvas in scene.canvases.values():
                    self.assertIs(canvas.layout_button.menu(), scene.layout_menu)
                    self.assertIs(canvas.view_options_button.parentWidget(), canvas.navigation)
                    self.assertIs(canvas.view_options_button.menu(), scene.view_options)
                    self.assertEqual(canvas.view_options_button.toolTip(), "View and grid" if english else "Вид и сетка")
                self.assertNotIn(scene.view_options.menuAction(), scene.display_menu.actions())
                self.assertEqual(editor.node_name.placeholderText(), "Solve camera" if english else "Рассчитать камеру")
                item, _ = editor.node_library._leaves["solve_camera"]
                self.assertEqual(item.text(0), editor.node_name.placeholderText())
                self.assertEqual(editor.canvas._cards["media"].title, "Камера")
                self.assertIn("Сетка", self.window.clip_name.text())
                self.assertIn("24.000 fps" if english else "24,000 кадр/с", self.window.clip_name.text())

        self.window.resize(930, 760)
        editor.set_vertical_graph(True)
        scene.quad_button.setChecked(True)
        self.wait_for(lambda: all(canvas.isVisible() for canvas in scene.canvases.values()))
        for canvas in scene.canvases.values():
            self.assertTrue(canvas.rect().contains(canvas.navigation.geometry()))
            for button in (canvas.display_button, canvas.layout_button, canvas.view_options_button):
                self.assertTrue(button.isVisible())
                self.assertTrue(canvas.navigation.rect().contains(button.geometry()))

    def test_persistent_viewer_errors_and_gaussian_counts_follow_language(self):
        scene = self.window.scene_view
        scene._solution = {"frames": []}
        scene._cpu_finished.emit(scene._generation, "prepare", None, Message("Файл сплат-сцены не найден."))
        self.assertEqual(scene.canvas.message, "3D view error. Splat scene file not found.")
        self.window._change_language("ru")
        self.assertEqual(scene.canvas.message, "Ошибка 3D-вида. Файл сплат-сцены не найден.")
        scene._ply = Path("example.ply")
        scene.mode_combo.setCurrentIndex(1)
        scene._gpu_count = 12345
        packet = json.dumps({"event": "error", "message": "В PLY отсутствуют конечные координаты."})
        renderer = Mock()
        renderer.readAllStandardOutput.return_value = ("SPLATS_VIEW " + packet + "\n").encode()
        with patch.object(scene, "_process", renderer):
            scene._gpu_stdout(renderer)
        scene.refresh_language()
        self.assertEqual(scene.canvas.message, "Ошибка 3D-вида. В PLY отсутствуют конечные координаты.")
        self.assertEqual(scene.count_label.text(), "12\u00a0345 гауссиан")
        self.window._change_language("en")
        self.assertEqual(scene.canvas.message, "3D view error. The PLY file has no finite coordinates.")
        self.assertEqual(scene.count_label.text(), "12,345 Gaussians")

    def test_manual_matte_keeps_saved_object_names_and_translates_tools(self):
        graph = Graph((Node("media", "footage", 0, 0), Node("matte", "matte", 220, 0)),
                      (Link("media", "image", "matte", "image"),))
        objects = [ObjectMatte.new("Камера"), ObjectMatte.new("Grid")]

        def seed(project):
            editable = edit_project(Context(project, graph), graph.node("matte"), Clip(project), create=True)
            save_mattes(editable, objects)

        self.open_graph(graph, prepare=seed)
        self.editor.canvas.select_node("matte")
        self.wait_for(lambda: self.editor.inline_workbench is not None and self.window.threads is None)
        for language in ("ru", "en", "ru"):
            with self.subTest(language=language):
                self.window._change_language(language)
                panel = self.editor.inline_workbench.matte_panel
                self.assertEqual([panel.objects.itemText(i) for i in range(panel.objects.count())],
                                 [obj.name for obj in objects])
                self.assertEqual(panel.prompt_tool.itemText(panel.prompt_tool.findData("brush")),
                                 "Brush" if language == "en" else "Кисть")
                self.assertEqual(panel.prompt_radius.toolTip(), "Brush radius in source pixels" if language == "en"
                                 else "Радиус кисти в исходных пикселях")
                self.assertEqual(self.editor.refine_edits.text(), "Apply saved matte edits" if language == "en"
                                 else "Применять правки матте")
        self.editor.canvas.select_node("media")
        self.wait_for(lambda: self.editor.inline_workbench is None)
        self.window._change_language("en")
        self.editor.canvas.select_node("matte")
        self.wait_for(lambda: self.editor.inline_workbench is not None and self.window.threads is None)
        self.assertEqual(self.editor.inline_workbench.matte_panel.objects.itemText(0), "Камера")

    def test_installed_module_with_name_matching_a_caption_keeps_its_title(self):
        modules = self.window._node_module_menu.modules
        modules.create("user_camera", "Футаж", "image")
        self.addCleanup(CATALOG.unregister, "user_camera")
        self.editor.reload_catalog()
        self.open_graph(Graph((Node("user", "user_camera", 240, 0),), ()))
        self.editor.canvas.select_node("user")
        for language in ("en", "ru", "en"):
            self.window._change_language(language)
            self.assertEqual(self.editor.node_name.placeholderText(), "Футаж")
            self.assertEqual(self.editor.canvas._cards["user"].title, "Футаж")
            self.assertEqual(self.editor.node_library._leaves["user_camera"][0].text(0), "Футаж")
            actions = self.editor.add.menu().findChildren(QAction)
            self.assertEqual(next(action.text() for action in actions if action.data() == "user_camera"), "Футаж")

    def test_project_and_file_dialogs_in_the_selected_application_language(self):
        # Pin the machine language to exercise the custom Qt picker independently of the test host.
        with patch("camtrack.interface.QLocale", wraps=QLocale) as locales:
            locales.system.return_value = QLocale("en_US")
            for language in ("ru", "en"):
                self.window._change_language(language)
                english = language == "en"
                self.assertEqual(self.app.testAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs), not english)
                picker = QFileDialog(self.window)
                picker.setOption(QFileDialog.Option.DontUseNativeDialog)
                self.assertEqual(picker.labelText(QFileDialog.DialogLabel.LookIn).replace("&", ""),
                                 "Look in:" if english else "Папка:")
                self.assertEqual(picker.labelText(QFileDialog.DialogLabel.FileType).replace("&", ""),
                                 "Files of type:" if english else "Тип файлов:")
                dialog = NewProjectDialog(self.window, self.root, video=Path("Камера.mov"))
                self.assertEqual(dialog.windowTitle(), "New Project" if english else "Новый проект")
                self.assertEqual(dialog.name.text(), "Камера")
                modules = NewNodeModule(self.window, self.window._node_module_menu.modules)
                box = modules.findChild(QDialogButtonBox)
                self.assertEqual(box.button(QDialogButtonBox.StandardButton.Cancel).text().replace("&", ""),
                                 "Cancel" if english else "Отмена")

    def test_delayed_project_dialog_error_uses_the_language_at_display_time(self):
        failure = ValueError(Message("Укажите название ноды и тип данных."))
        self.window._change_language("ru")
        dialog = NewProjectDialog(self.window, self.root, video=Path("Camera.mov"))
        with patch("camtrack.new_project.create_project", side_effect=failure):
            dialog._create()
        self.assertEqual(dialog.issue.text(), "Укажите название ноды и тип данных.")
