"""Every workflow video import creates a project and a saved Footage node."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import time

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QDialog

from qt_test_helpers import close_test_window

from camtrack.node_graph import load_graph
from camtrack.project import ShotProject, create_project
from camtrack.workflow_window import WorkflowWindow


class WorkflowImportTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        preferences = QSettings(str(self.directory / "prefs.ini"), QSettings.Format.IniFormat)
        self.window = WorkflowWindow(self.directory, settings=preferences)
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.show()
        self.addCleanup(close_test_window, self.window)
        self.errors = []
        self.window._problem = self.errors.append

    def _make_plate(self, _video, _projects, *, into, requested_fps, **_options):
        frames = [{"index": index, "time_seconds": index / 25., "file_name": f"{index:06d}.png"} for index in range(2)]
        into.data.update(frames=frames, image_size=[16, 12], fps=requested_fps or "24/1")
        raster = QImage(16, 12, QImage.Format.Format_RGB32)
        raster.fill(0xff556677)
        for frame in frames:
            if not raster.save(str(into.frame_path(frame["index"]))):
                raise OSError("could not save the test frame")
        into.save()
        return into

    def test_picker_and_drop_have_the_same_project_dialog_and_footage(self):
        self.assertTrue(self.window.open_button.isHidden())
        self.assertTrue(self.window.import_button.isHidden())
        for method, title in (("_import", "Picker shot"), ("_import_dropped", "Dropped shot")):
            target = create_project(self.directory, title)
            source = self.directory / (title + ".mov")
            dialog = SimpleNamespace(project=target, requested_fps="25/1", exec=lambda: QDialog.DialogCode.Accepted)
            with patch("camtrack.workflow_window.QFileDialog.getOpenFileName", return_value=(str(source), "")), patch(
                    "camtrack.workflow_window.NewProjectDialog", return_value=dialog) as create, patch(
                    "camtrack.workflow_window.find_ffmpeg", return_value=Path("ffmpeg.exe")), patch(
                    "camtrack.workflow_window.find_ffprobe", return_value=Path("ffprobe.exe")), patch(
                    "camtrack.workflow_window.import_video", side_effect=self._make_plate):
                if method == "_import":
                    self.window._import()
                else:
                    self.window._import_dropped(source)
                self.assertEqual(create.call_args.kwargs["video"], source)
                deadline = time.monotonic() + 10
                while self.window.threads and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.005)
                self.assertIsNone(self.window.threads)
                self.assertFalse(self.errors, self.errors)
            reopened = ShotProject.open(target.directory)
            footage, = load_graph(reopened, starter=False, workflow=True).nodes
            self.assertEqual(footage.kind, "footage")
            self.assertEqual(footage.params["fps"], "25/1")
            self.assertEqual(self.window.node_editor.canvas.selected_id, footage.id)

    def test_rejected_project_dialog_leaves_graph_unmodified(self):
        selected = self.directory / "cancelled.mov"
        dialog = SimpleNamespace(exec=lambda: QDialog.DialogCode.Rejected)
        with patch("camtrack.workflow_window.NewProjectDialog", return_value=dialog), patch(
                "camtrack.workflow_window.find_ffmpeg", return_value=Path("ffmpeg.exe")), patch(
                "camtrack.workflow_window.find_ffprobe", return_value=Path("ffprobe.exe")), patch(
                "camtrack.workflow_window.import_video") as importer:
            self.window._import_dropped(selected)
        importer.assert_not_called()
        self.assertIsNone(self.window.project)
