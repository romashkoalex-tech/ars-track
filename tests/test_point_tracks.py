import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from qt_test_helpers import close_test_window, discard_workspace

from camtrack.gui import MainWindow
from camtrack.point_tracks import PointTrack, Sample, follow_point
from camtrack.project import ShotProject


def position(index):
    return 95.5 + index*4, 68.5 + index*2


def sample_project(directory, *, occluded=()):
    rng = np.random.default_rng(23)
    template = cv2.GaussianBlur(rng.integers(0, 256, (196, 270), dtype=np.uint8), (3, 3), .65)
    frames = []
    for i in range(14):
        frames.append(dict(index=i, time_seconds=i/25., file_name=f"{i:06d}.png", source_frame=i+10,
                           source_time_seconds=(i+10)/25.))
    project = ShotProject(directory, dict(version=1, fps="25/1", title="2D test", image_size=[270,196], frames=frames,
                                          tracking_range=[1,12]))
    project.frames_dir.mkdir()
    for i, frame in enumerate(frames):
        if i in occluded:
            gray = np.full_like(template, 180)
        else:
            gray = cv2.warpAffine(template, np.float32([[1,0,4*i], [0,1,2*i]]), (270,196))
        cv2.imencode(".png", gray)[1].tofile(project.frame_path(i))
    project.save()
    return project


class PointTracksTest(unittest.TestCase):
    def test_bidirectional_motion_range_and_subpixel_coordinates(self):
        with TemporaryDirectory() as temp:
            project = sample_project(Path(temp))
            original = PointTrack(3,"Plant",16,{5:Sample(*position(5),True)})
            tracked, count, gaps = follow_point(project, original, 5, 0)
            self.assertFalse(gaps)
            self.assertEqual(count, 11)
            self.assertEqual(set(tracked.samples), set(range(1,13)))
            self.assertEqual(tracked.samples[5], original.samples[5])
            self.assertEqual(set(original.samples), {5})
            for i,sample in tracked.samples.items():
                np.testing.assert_allclose((sample.x,sample.y), position(i), atol=.12, rtol=0)

    def test_stop_at_occlusion_and_resume_at_manual_key(self):
        with TemporaryDirectory() as temp:
            project = sample_project(Path(temp), occluded=(6,7))
            old_samples = {
                2:Sample(*position(2),True), 6:Sample(115,97,False),
                8:Sample(*position(8),True), 13:Sample(*position(13),False),
            }
            original = PointTrack(1,"Wall",16,old_samples)
            before = original.record()
            tracked, _, gaps = follow_point(project, original, 2, 1)
            self.assertEqual(gaps, [6])
            self.assertEqual(set(tracked.samples), {2,3,4,5,8,9,10,11,12,13})
            self.assertEqual(tracked.samples[8], old_samples[8])
            self.assertEqual(tracked.samples[13], old_samples[13])
            with self.assertRaises(ValueError):
                follow_point(project, PointTrack(4,"Edge",16,{2:Sample(2,2,True)}), 2, 1)
            with self.assertRaises(ValueError):
                follow_point(project, PointTrack(5,"Blank",16,{6:Sample(*position(6),True)}), 6, 1)
            cancel = Event()
            with self.assertRaises(InterruptedError):
                follow_point(project, original, 2, 0, cancel=cancel, progress=lambda _: cancel.set())
            self.assertEqual(original.record(), before)


class PointTracksUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_until(self, predicate, timeout=6.):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.app.processEvents()
            if predicate():
                return
            time.sleep(.005)
        self.fail("Qt did not reach the expected state")

    def test_unsolved_split_track_repair_save_and_csv(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            project = sample_project(root, occluded=(6,7))
            window = MainWindow(settings=QSettings(str(root/"prefs.ini"), QSettings.Format.IniFormat))
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            window.show()
            recipient = root/"мои точки.csv"

            def click_point(where, button):
                button.click()
                self.wait_until(lambda: window.plate.user_point_radius is not None)
                widget = window.plate
                at = widget._plot(widget._letterbox(), *where).toPoint()
                QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=at)

            try:
                window.open_project(project)
                window._change_language("en")
                self.assertEqual(window.tabs.tabText(window.tabs.indexOf(window.point_tab)), "2D tracks")
                window.tabs.setCurrentWidget(window.point_tab)
                window.view_tabs.setCurrentIndex(2)
                window._seek(3)
                self.wait_until(lambda: window._displayed_index == 3)
                self.assertIsNone(window.solution)
                panel = window.point_panel
                panel.radius.setValue(17)
                click_point(position(3), panel.add)
                seed = window.user_tracks[1].samples[3]
                self.assertTrue(seed.manual)
                np.testing.assert_allclose((seed.x,seed.y), position(3), atol=1.1, rtol=0)

                panel.name.setText("Маркер автобуса")
                panel.name.editingFinished.emit()
                with patch.object(window, "_problem") as problem:
                    panel.forward.click()
                    self.wait_until(lambda: window.threads is None and window._displayed_index == 6)
                    problem.assert_not_called()
                self.assertEqual(set(window.user_tracks[1].samples), {3,4,5})
                self.assertIn("Position missing", panel.sample.text())
                window._seek(8)
                self.wait_until(lambda: window._displayed_index == 8)
                click_point(position(8), panel.place)
                panel.forward.click()
                self.wait_until(lambda: window.threads is None)
                self.assertTrue(window.user_tracks[1].samples[8].manual)
                self.assertEqual(set(window.user_tracks[1].samples), {3,4,5,8,9,10,11,12})

                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(recipient), "CSV (*.csv)")):
                    panel.export.click()
                with recipient.open("r", encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 8)
                self.assertEqual(rows[0]["track_name"], "Маркер автобуса")
                self.assertEqual((rows[0]["frame"], rows[0]["project_index"], rows[0]["source_frame_index"]), ("4","3","13"))
                with discard_workspace(window):
                    window.close_project_action.trigger()
                self.assertFalse(window.user_tracks)
                self.assertFalse(window.plate.user_points)
                window.open_project(ShotProject.open(root))
                self.assertEqual(window.user_tracks[1].radius, 17)
                self.assertEqual(len(window.user_tracks[1].samples), 8)
                self.assertIsNone(window.solution)
            finally:
                if window.threads:
                    window._cancel()
                    self.wait_until(lambda: not window.threads)
                close_test_window(window)

    def test_import_uses_native_dialog_options(self):
        window = MainWindow()
        try:
            with (patch("camtrack.gui.find_ffmpeg", return_value=Path("ffmpeg.exe")),
                  patch("camtrack.gui.find_ffprobe", return_value=Path("ffprobe.exe")),
                  patch.object(QFileDialog, "getOpenFileName", return_value=("", "")) as dialog):
                window.import_button.click()
            dialog.assert_called_once()
            self.assertFalse(dialog.call_args.kwargs.get("options", QFileDialog.Option(0))
                             & QFileDialog.Option.DontUseNativeDialog)
            self.assertIn("*.mov", dialog.call_args.args[3])
            self.assertIsNone(window.project)
        finally:
            window.close()
