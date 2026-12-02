from pathlib import Path
import json
import tempfile
import time
import unittest
from unittest.mock import patch

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from camtrack import APP_AUTHOR, APP_NAME, __version__
from camtrack.gui import MainWindow
from camtrack.new_project import NewProjectDialog
from camtrack.project import ShotProject, create_project
from qt_test_helpers import close_test_window
from test_scene_settings import sample_shot


class FileMenuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project, _, _ = sample_shot(self.root)
        self.window = MainWindow(self.root, settings=QSettings(str(self.root / "prefs.ini"), QSettings.Format.IniFormat))
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.addCleanup(close_test_window, self.window)

    def answer_close(self, action, button):
        shown = []

        def answer():
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, QMessageBox):
                roles = QMessageBox.ButtonRole
                button_roles = {QMessageBox.StandardButton.Save: roles.AcceptRole,
                                QMessageBox.StandardButton.Discard: roles.DestructiveRole,
                                QMessageBox.StandardButton.Cancel: roles.RejectRole}
                buttons = {dialog.buttonRole(control): control for control in dialog.buttons()}
                captions = [buttons[role].text() for role in button_roles.values()]
                shown.append((dialog.text(), dialog.informativeText(), captions))
                buttons[button_roles[button]].click()

        timer = QTimer(singleShot=True, interval=0)
        timer.timeout.connect(answer)
        timer.start()
        try:
            action()
        finally:
            timer.stop()
        self.assertEqual(len(shown), 1)
        return shown[0]

    def wait_for(self, ready):
        end = time.monotonic() + 3
        while not ready() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(.003)
        self.assertTrue(ready())

    def test_save_close_and_restore_through_menu(self):
        w = self.window
        self.assertFalse(w.save_action.isEnabled())
        self.assertFalse(w.close_project_action.isEnabled())
        self.assertEqual(w.save_action.shortcut().toString(), "Ctrl+S")
        self.assertEqual(w.close_project_action.shortcut().toString(), "Ctrl+W")
        w.open_project(self.project)
        w._change_language("en")
        w._change_theme("light")
        self.assertEqual(w.save_action.text(), "Save Project")
        self.assertEqual(w.close_project_action.text(), "Close Project")
        w.solve_profile.setCurrentIndex(w.solve_profile.findData("preview"))
        w.slider.setValue(2)
        w.focal.setValue(650)
        w.after_effects.setChecked(True)
        w.brush.setValue(47)
        w.point_size.setValue(11)
        w.scene_panel.pick("origin")
        w._select_track(2, "reference")
        w.scene_panel.apply_button.click()
        w.view_tabs.setCurrentIndex(2)
        w.save_action.trigger()
        manifest = self.root / "project.json"
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(saved["workspace"]["frame"], 2)
        self.assertEqual(saved["workspace"]["view"], "split")
        self.assertIn("Project saved", w.status.text())
        w._start_play(-1)
        prompt, details, captions = self.answer_close(w.close_project_action.trigger, QMessageBox.StandardButton.Discard)
        self.assertEqual(prompt, "Save the workspace for “Шот {A}” before closing?")
        self.assertIn("playback range", details)
        self.assertIn("are saved as you work", details)
        self.assertEqual(captions, ["Save", "Close without saving workspace", "Cancel"])
        self.app.processEvents()
        self.assertIsNone(w.project)
        self.assertIsNone(w.solution)
        self.assertIsNone(w.alignment)
        self.assertIsNone(w._displayed_index)
        self.assertFalse(w.timer.isActive())
        self.assertFalse(w._plate_retry.isActive())
        self.assertTrue(w.plate.image.isNull())
        self.assertIsNone(w.plate.mask)
        self.assertFalse(w.timeline.frames)
        self.assertIsNone(w.timeline.tracking_range)
        self.assertTrue(all(c.image.isNull() for c in w.scene_view.canvases.values()))
        self.assertFalse(w.save_action.isEnabled())
        self.assertFalse(w.close_project_action.isEnabled())
        self.assertEqual(w.log.toPlainText(), "")
        self.assertEqual(w.brush.value(), 32)
        self.assertEqual(w.point_size.value(), 5)
        self.assertEqual((w.view_tabs.currentIndex(), w.tabs.currentIndex(), w.slider.maximum()), (0, 0, 0))
        self.assertEqual((w.preferences.language, w.preferences.theme), ("en", "light"))
        w.open_project(ShotProject.open(manifest))
        self.assertEqual((w.slider.value(), w.view_tabs.currentIndex(), w.brush.value()), (2, 2, 47))
        self.assertTrue(w.preview_mode)
        self.assertEqual(w.focal.value(), 650)
        self.assertEqual(w.point_size.value(), 11)
        self.assertTrue(w.after_effects.isChecked())
        self.assertEqual(w.scene_panel.picks["origin"], 2)

    def test_exit_menu_can_cancel_and_native_window_close_saves(self):
        w = self.window
        w.show()
        w.open_project(self.project)
        w._change_language("ru")
        self.assertEqual(w.exit_action.text(), "Выход")
        w._seek(2)
        before = (self.root / "project.json").read_bytes()
        _, _, captions = self.answer_close(w.exit_action.trigger, QMessageBox.StandardButton.Cancel)
        self.assertEqual(captions, ["Сохранить", "Закрыть без сохранения рабочей области", "Отмена"])
        self.assertTrue(w.isVisible())
        self.assertFalse(w.node_editor._closed)
        self.assertIs(w.project, self.project)
        self.assertEqual((self.root / "project.json").read_bytes(), before)
        self.answer_close(w.close, QMessageBox.StandardButton.Save)
        self.assertFalse(w.isVisible())
        self.assertEqual(ShotProject.open(self.root).data["workspace"]["frame"], 2)

    def test_empty_window_exits_without_save_dialog(self):
        self.window.show()
        with patch.object(QMessageBox, "exec", side_effect=AssertionError("Unexpected save dialog")):
            self.assertTrue(self.window.close())

    def test_discard_ignores_workspace_changes_and_keeps_autosaved_edits(self):
        w = self.window
        w.open_project(self.project)
        w.save_action.trigger()
        w._seek(2)
        self.project.set_tracking_range(0, 1)
        self.answer_close(w.close_project_action.trigger, QMessageBox.StandardButton.Discard)
        reopened = ShotProject.open(self.root)
        self.assertEqual(reopened.tracking_range, (0, 1))
        self.assertEqual(reopened.data["workspace"]["frame"], 0)

    def test_open_different_project_uses_the_same_confirmation(self):
        w = self.window
        w.open_project(self.project)
        other = create_project(self.root, "Second shot")
        w._seek(2)
        before = (self.root / "project.json").read_bytes()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(other.directory / "project.json"), "")):
            self.answer_close(w._open, QMessageBox.StandardButton.Cancel)
            self.assertIs(w.project, self.project)
            self.assertEqual((self.root / "project.json").read_bytes(), before)
            self.answer_close(w._open, QMessageBox.StandardButton.Save)
        self.assertEqual(w.project.directory, other.directory)
        self.assertEqual(ShotProject.open(self.root).data["workspace"]["frame"], 2)

    def test_open_current_project_preserves_pending_workspace(self):
        w = self.window
        w.open_project(self.project)
        w._seek(2)
        w._playback_range = (1, 2)
        selected = (str(self.root / "project.json"), "")
        with patch.object(QFileDialog, "getOpenFileName", return_value=selected):
            w._open()
        self.assertIs(w.project, self.project)
        self.assertEqual((w.slider.value(), w._playback_range), (2, (1, 2)))

    def test_canceling_close_does_not_create_replacement(self):
        self.window.open_project(self.project)
        dialog = NewProjectDialog(self.window, self.root, before_create=self.window._confirm_project_switch)
        dialog.name.setText("Replacement")
        self.answer_close(dialog._create, QMessageBox.StandardButton.Cancel)
        self.assertIsNone(dialog.project)
        self.assertIs(self.window.project, self.project)
        self.assertFalse(any(path.parent != self.root for path in self.root.rglob("project.json")))

    def test_save_error_keeps_previous_manifest_and_project(self):
        w = self.window
        w.open_project(self.project)
        w.save_action.trigger()
        saved = self.project.data["workspace"].copy()
        before = (self.root / "project.json").read_bytes()
        w.slider.setValue(2)
        with patch("camtrack.project.write_json", side_effect=PermissionError("read only")), patch.object(w, "_problem") as problem:
            self.answer_close(w.close_project_action.trigger, QMessageBox.StandardButton.Save)
        problem.assert_called_once()
        self.assertIs(w.project, self.project)
        self.assertEqual(w.project.data["workspace"], saved)
        self.assertEqual((self.root / "project.json").read_bytes(), before)

    def test_close_during_work_ignores_late_result(self):
        w = self.window
        w.open_project(self.project)
        published = []
        def work(progress, cancel):
            cancel.wait(5)
            return "late result"
        w._start("Расчёт камеры", work, published.append)
        self.assertFalse(w.save_action.isEnabled())
        _, details, _ = self.answer_close(w.close_project_action.trigger, QMessageBox.StandardButton.Cancel)
        self.assertIn("текущая операция будет остановлена", details)
        self.assertIs(w.project, self.project)
        self.assertFalse(w.threads[1].cancel.is_set())
        self.answer_close(w.close_project_action.trigger, QMessageBox.StandardButton.Save)
        with patch.object(w, "_confirm_project_save", side_effect=AssertionError("Unexpected repeated confirmation")):
            self.wait_for(lambda: w.project is None)
        self.assertIsNone(w.project)
        self.assertFalse(published)
        w.open_project(ShotProject.open(self.root))
        self.assertTrue(w.save_action.isEnabled())

    def test_delayed_save_failure_keeps_window_and_completed_result(self):
        w = self.window
        w.show()
        w.open_project(self.project)
        completed = []
        w._start("Расчёт камеры", lambda _report, cancel: cancel.wait(5), completed.append)
        with patch.object(w.project, "save", side_effect=PermissionError("read only")), patch.object(w, "_problem") as problem:
            self.answer_close(w.exit_action.trigger, QMessageBox.StandardButton.Save)
            self.wait_for(lambda: w._pending_close is None)
        problem.assert_called_once()
        self.assertTrue(w.isVisible())
        self.assertIs(w.project, self.project)
        self.assertIsNone(w.threads)
        self.assertEqual(completed, [True])

    def test_about_shows_name_version_author_and_icon_in_both_languages(self):
        w = self.window
        self.assertIn(APP_NAME, w.windowTitle())
        for size in (16, 32, 64, 256):
            self.assertFalse(w.windowIcon().pixmap(size).isNull())
        for language, menu, version, author in (("en", "About", "Version", "Author"),
                                                 ("ru", "О программе", "Версия", "Автор")):
            w._change_language(language)
            self.assertEqual(w.about_menu.title(), menu)
            captured = []
            def inspect():
                dialog = QApplication.activeModalWidget()
                captured.extend((dialog.text(), dialog.informativeText()))
                dialog.accept()
            QTimer.singleShot(0, inspect)
            w.about_action.trigger()
            self.assertEqual(captured[0], APP_NAME)
            self.assertIn(version + " " + __version__, captured[1])
            self.assertIn(author + " · " + APP_AUTHOR, captured[1])
