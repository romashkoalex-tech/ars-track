"""Check preview navigation and reversible edits to an existing matte."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from qt_test_helpers import close_test_window

from camtrack.gui import MainWindow
from camtrack.matte import MatteTake, ObjectMatte, matte_path, matte_root, save_mattes
from camtrack.matte_edit import load_edits
from camtrack.project import ShotProject
from camtrack.viewer import PlateView


class ShotEditingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_wheel_keeps_source_point_and_actual_pixels_allow_pan(self):
        view = PlateView()
        self.addCleanup(view.close)
        view.resize(740, 500)
        image = QImage(1920, 1080, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.black)
        view.set_content(image, None, None, None, set())
        view.show()
        self.app.processEvents()
        position = QPointF(285, 230)
        original = view._to_source(position, view._letterbox())
        wheel = QWheelEvent(position, position, QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.ScrollUpdate, False)
        self.app.sendEvent(view, wheel)
        self.assertEqual(view._to_source(position, view._letterbox()), original)
        view.actual_size()
        self.assertAlmostEqual(view._letterbox().width() * view.devicePixelRatioF(), 1920)
        center = view._letterbox().center()
        QTest.mousePress(view, Qt.MouseButton.MiddleButton, pos=QPoint(370, 250))
        QTest.mouseMove(view, QPoint(400, 269))
        QTest.mouseRelease(view, Qt.MouseButton.MiddleButton, pos=QPoint(400, 269))
        self.assertEqual(view._letterbox().center() - center, QPointF(30, 19))

    def test_adjustment_undo_redo_keeps_source_matte(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            project = ShotProject(root, dict(
                version=1, title="Matte correction", fps="24/1", image_size=[128, 72],
                frames=[{"index": i, "file_name": f"{i:06d}.png", "time_seconds": i / 24} for i in range(2)],
            ))
            project.frames_dir.mkdir()
            alpha = np.zeros((72, 128), np.uint16)
            alpha[18:54, 36:92] = 65535
            obj = ObjectMatte.new("Subject").with_point(0, 64, 36, True)
            obj = ObjectMatte(obj.id, obj.name, obj.points, MatteTake("a" * 32, 0, 1, obj.signature(0, 1), False))
            for index in range(2):
                image = QImage(128, 72, QImage.Format.Format_RGB32)
                image.fill(Qt.GlobalColor.gray)
                image.save(str(project.frame_path(index)))
                path = matte_path(matte_root(project), obj, index)
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imencode(".png", alpha)[1].tofile(path)
            save_mattes(project, (obj,))
            project.save()
            original_bytes = path.read_bytes()
            window = MainWindow(settings=QSettings(str(root / "prefs.ini"), QSettings.Format.IniFormat))
            try:
                window.show()
                window.open_project(project)
                window.tabs.setCurrentWidget(window.matte_tab)
                panel = window.matte_panel
                panel.tuning_tabs.setCurrentWidget(panel.tuning_page)
                panel.outline.setValue(2.25)
                self.assertEqual(load_edits(matte_root(project))[obj.id].global_settings.shift, 2.25)
                window.undo_action.trigger()
                self.assertNotIn(obj.id, load_edits(matte_root(project)))
                window.redo_action.trigger()
                self.assertEqual(load_edits(matte_root(project))[obj.id].global_settings.shift, 2.25)
                self.assertEqual(path.read_bytes(), original_bytes)
            finally:
                close_test_window(window)
                # A running preview read can still hold a source PNG open during Windows cleanup.
                window._plate_pool.shutdown(wait=True)
