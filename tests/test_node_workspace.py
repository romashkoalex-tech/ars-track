"""The real Nodes tab persists edits and presents the most recent requested frame."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from qt_test_helpers import close_test_window, discard_workspace

from camtrack.gui import MainWindow
from camtrack.node_editor import _render_preview
from camtrack.node_graph import graph_path, load_graph
from camtrack.project import ShotProject


class NodeWorkspaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        frames = [{"index": i, "time_seconds": i / 24, "file_name": f"{i:06d}.png"} for i in range(3)]
        self.project = ShotProject(root, {"version": 1, "title": "Nodes test", "fps": "24", "frames": frames,
                                          "image_size": [80, 40]})
        self.project.frames_dir.mkdir()
        for index, color in enumerate(("red", "green", "blue")):
            image = QImage(80, 40, QImage.Format.Format_RGB32)
            image.fill(QColor(color))
            self.assertTrue(image.save(str(self.project.frame_path(index))))
        self.project.save(workspace={"node_preview_mode": "image"})
        self.window = MainWindow(settings=QSettings(str(root / "prefs.ini"), QSettings.Format.IniFormat))
        self.addCleanup(close_test_window, self.window)
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.show()
        self.window.open_project(self.project)
        self.editor = self.window.node_editor

    def wait(self, ready):
        deadline = time.monotonic() + 3
        while not ready() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.004)
        self.assertTrue(ready())

    def test_workspace_round_trips_graph_history_and_frame(self):
        window, editor = self.window, self.editor
        self.assertFalse(graph_path(self.project).exists())
        window.tabs.setCurrentWidget(window.nodes_tab)
        self.assertTrue(editor.active)
        self.assertEqual(editor.canvas.selected_id, "z_range")
        editor.far.setValue(.75)
        self.assertEqual(load_graph(self.project).node("z_range").params["far"], .75)
        self.assertFalse(load_graph(self.project).node("z_range").params["auto"])
        window.undo_action.trigger()
        self.assertTrue(load_graph(self.project).node("z_range").params["auto"])
        window.redo_action.trigger()
        self.assertEqual(editor.far.value(), .75)
        window.slider.setValue(2)
        window.save_action.trigger()
        with discard_workspace(window):
            window.close_project_action.trigger()
        self.assertFalse(editor.active)
        self.assertIs(window.transport.parentWidget(), window.playback_panel)
        window.open_project(ShotProject.open(self.project.directory))
        self.assertTrue(editor.active)
        self.assertEqual(window.tabs.currentIndex(), window.tabs.indexOf(window.nodes_tab))
        self.assertEqual(window.slider.value(), 2)
        self.assertEqual(editor.far.value(), .75)

    def test_obsolete_preview_is_discarded_on_seek(self):
        entered, resume = Event(), Event()
        shown = []
        self.editor.frame_presented.connect(shown.append)

        def delayed(request):
            if request.index == 0:
                entered.set()
                if not resume.wait(4):
                    raise AssertionError("First preview was not released")
            return _render_preview(request)

        with patch("camtrack.node_editor._render_preview", delayed):
            try:
                self.window.tabs.setCurrentWidget(self.window.nodes_tab)
                self.wait(entered.is_set)
                self.window._seek(2)
            finally:
                resume.set()
            self.wait(lambda: self.window._displayed_index == 2 and self.editor._future is None)
        self.assertNotIn(0, shown)
        self.assertEqual(self.editor.plate.image.pixelColor(0, 0), QColor("blue"))


if __name__ == "__main__":
    unittest.main()
