from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PySide6.QtGui import QColor, QImage

from camtrack.playback import SplitPlateBuffer, display_size, read_preview_plate
from camtrack.preview_media import proxy_path


class ControlledPool:
    def __init__(self):
        self.jobs = []

    def submit(self, decoder, path, size):
        job = Future()
        job.set_running_or_notify_cancel()
        self.jobs.append(job)
        return job


class SplitBufferTests(unittest.TestCase):
    def setUp(self):
        self.buffer = SplitPlateBuffer(ControlledPool())
        self.project = SimpleNamespace(directory=Path("shot"), tracking_range=(10, 12), image_size=(3840, 2160),
                                       frame_path=lambda index: Path(f"{index}.png"))

    def test_hidpi_panel_reads_only_visible_resolution(self):
        self.assertEqual(display_size(self.project.image_size, (475, 413), 2.), (960, 540))
        self.assertEqual(display_size((320, 180), (1300, 830), 2.), (320, 180))
        self.assertEqual(display_size((2160, 3840), (475, 413), 2.), (468, 832))

    def test_reverse_range_and_loop_do_not_decode_outside_shot(self):
        request = self.buffer.request
        self.assertEqual(request(self.project, (160, 90), 11, -1, True), [11, 10, 12])
        self.assertEqual(request(self.project, (160, 90), 11, -1, False), [11, 10])

    def test_late_completion_after_project_or_size_change_is_discarded(self):
        self.buffer.request(self.project, (128, 72), 10, 0, False)
        first = self.buffer.pool.jobs[-1]
        self.project.directory = Path("second")
        self.buffer.request(self.project, (128, 72), 10, 0, False)
        second = self.buffer.pool.jobs[-1]
        self.buffer.request(self.project, (192, 108), 10, 0, False)
        first.set_result(QImage(128, 72, QImage.Format.Format_RGB32))
        second.set_result(QImage(128, 72, QImage.Format.Format_RGB32))
        self.buffer.request(self.project, (192, 108), 10, 0, False)
        self.assertIsNone(self.buffer.image(10))
        self.buffer.pool.jobs[-1].set_result(QImage(192, 108, QImage.Format.Format_RGB32))
        self.buffer.request(self.project, (192, 108), 10, 0, False)
        self.assertEqual(self.buffer.image(10).width(), 192)

    def test_disk_proxy_is_discarded_after_its_source_changes(self):
        with TemporaryDirectory() as folder:
            frame = Path(folder) / "frame.png"
            proxies = Path(folder) / "playback"
            image = QImage(1600, 64, QImage.Format.Format_RGB32)
            image.fill(QColor("red"))
            self.assertTrue(image.save(str(frame)))
            before = read_preview_plate(frame, (800, 32), source_size=(1600, 64), proxies=proxies)
            first = proxy_path(proxies, frame)
            self.assertTrue(first.is_file())
            self.assertGreater(before.pixelColor(0, 0).red(), 240)

            change = QImage(1600, 64, QImage.Format.Format_RGB32)
            change.fill(QColor("blue"))
            for x in range(0, 1600, 2):
                change.setPixelColor(x, 4, QColor("white"))
            self.assertTrue(change.save(str(frame)))
            updated = read_preview_plate(frame, (800, 32), source_size=(1600, 64), proxies=proxies)
            self.assertNotEqual(first, proxy_path(proxies, frame))
            self.assertGreater(updated.pixelColor(0, 31).blue(), 240)
