from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from camtrack.node_graph import Graph, Node, load_graph, save_graph
from camtrack.playback import PreviewPlates
from camtrack.project import create_project, ShotProject
from camtrack.project_reset import reset_project_to_footage
from camtrack.workflow_window import WorkflowWindow

from qt_test_helpers import close_test_window


class ProjectResetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.project = create_project(self.root, "Fixture", {"frames": "plate/frames", "work": "internal/work"})
        self.source = self.project.directory / "plate" / "original.mov"
        self.source.write_bytes(b"original media")
        self.export = self.project.subdir("exports") / "delivered.exr"
        self.export.write_bytes(b"existing export")
        self.project.data.update(
            source=self.source.relative_to(self.project.directory).as_posix(), image_size=[64, 48],
            frames=[{"file_name": f"{index:06d}.png", "index": index, "time_seconds": index / 24}
                    for index in range(2)], workspace={"frame": 1},
        )
        self.project.save()
        for frame in range(2):
            image = QImage(64, 48, QImage.Format.Format_RGB32)
            image.fill(Qt.GlobalColor.red)
            self.assertTrue(image.save(str(self.project.frame_path(frame))))
        save_graph(self.project, Graph((Node("footage", "footage", 0, 0), Node("depth", "depth", 240, 0))),
                   workflow=True)
        self.old_paths = [self.project.subdir("work") / "graph" / "cache.json",
                          self.project.subdir("work") / "playback-v1" / "old.png",
                          self.project.masks_dir / "mask.png", self.project.subdir("splats") / "scene.ply"]
        for path in self.old_paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"generated")

    def assert_fresh(self, project):
        self.assertEqual(self.source.read_bytes(), b"original media")
        self.assertEqual(self.export.read_bytes(), b"existing export")
        self.assertTrue(all(project.frame_path(index).is_file() for index in range(2)))
        self.assertTrue(all(not path.exists() for path in self.old_paths))
        graph = load_graph(project, starter=False, workflow=True)
        self.assertEqual([node.kind for node in graph.nodes], ["footage"])
        self.assertNotIn("workspace", project.data)
        self.assertEqual(project.tracking_range, (0, 1))

    def test_reset_discards_cached_and_legacy_results(self):
        solutions = [self.project.solution_path(preview, before_splats=before)
                     for preview in (False, True) for before in (False, True)]
        for path in solutions:
            path.write_bytes(b"old result")
        fresh, remaining = reset_project_to_footage(self.project)
        self.assertIsNone(remaining)
        self.assert_fresh(fresh)
        self.assertTrue(all(not path.exists() for path in solutions))
        self.assert_fresh(ShotProject.open(fresh.directory))

    def test_original_video_inside_managed_folder_blocks_reset(self):
        self.project.data["source"] = self.old_paths[0].relative_to(self.project.directory).as_posix()
        self.project.save()
        with self.assertRaises(ValueError):
            reset_project_to_footage(self.project)
        self.assertTrue(all(path.is_file() for path in self.old_paths))

    def test_publication_error_restores_prior_project(self):
        manifest = self.project.directory / "project.json"
        original = manifest.read_bytes()
        replace_path = Path.replace

        def reject_manifest(source, destination):
            if destination == manifest:
                raise PermissionError("Fixture does not allow manifest replacement")
            return replace_path(source, destination)

        with patch.object(Path, "replace", reject_manifest), self.assertRaises(PermissionError):
            reset_project_to_footage(self.project)
        self.assertEqual(manifest.read_bytes(), original)
        self.assertTrue(all(path.is_file() for path in self.old_paths))
        self.assertEqual(len(load_graph(self.project, workflow=True).nodes), 2)

    def test_menu_confirms_reset_and_reopens_footage(self):
        settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        with patch("camtrack.node_module_menu.modules_directory", return_value=self.root / "modules"):
            window = WorkflowWindow(settings=settings)
        self.addCleanup(close_test_window, window)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        self.assertTrue(window.open_project(self.project))
        status_line = window.log_button.parentWidget().layout().itemAt(0).layout()
        self.assertEqual(status_line.indexOf(window.job_progress_row), status_line.indexOf(window.log_button) - 1)
        self.assertEqual(window.activity.maximumWidth(), 92)
        action = window.reset_results_action
        self.assertTrue(action.isEnabled())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
            action.trigger()
        self.assertIs(window.project, self.project)
        self.assertTrue(all(path.is_file() for path in self.old_paths))
        with (patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes),
              patch.object(window, "_problem") as problem):
            action.trigger()
            deadline = monotonic() + 8
            while window.threads and monotonic() < deadline:
                QTest.qWait(20)
            self.assertIsNone(window.threads)
            problem.assert_not_called()
        self.assert_fresh(window.project)
        self.assertEqual(window.node_editor._pinned, "footage")

    def test_direct_preview_decodes_each_frame_once(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            plates = PreviewPlates(self.project, pool)
            with patch.object(plates, "_decode", wraps=plates._decode) as decode:
                for index in (0, 1, 0, 1, 0):
                    self.assertFalse(plates.image(index, 64).isNull())
                self.assertEqual(decode.call_count, 2)
