"""Worker counters drive progress and ETA until a real terminal result."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication

from camtrack.gui import MainWindow
from camtrack.i18n import Message, set_language
from camtrack.job_preview import JobNode
from camtrack.job_progress import JobProgress, progress_caption
from camtrack.solver import _colmap_progress, _registration_progress


class JobProgressTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.

    def tearDown(self):
        set_language("ru")

    def test_eta_uses_measured_rate_and_disappears_when_stalled(self):
        model = JobProgress("rvm_matte", clock=lambda: self.now)
        set_language("en")
        self.assertIsNone(model.snapshot().percent)
        self.assertIn("ETA unavailable", progress_caption(model.snapshot()))
        model.observe("RVM · CUDA · 4 / 20")
        self.assertEqual(model.snapshot().percent, 20)
        self.assertIsNone(model.snapshot().remaining)
        self.now = 2.
        model.observe("RVM · CUDA · 8 / 20")
        self.assertEqual(model.snapshot().remaining, 6.)
        self.assertEqual(progress_caption(model.snapshot()), "40% · remaining ≈ 00:06")
        self.now = 3.
        model.observe("RVM · CUDA · 7 / 20")
        self.assertEqual((model.snapshot().percent, model.snapshot().remaining), (40, 5.))
        self.now = 12.
        self.assertIsNone(model.snapshot().remaining)
        model.observe("RVM · CPU · 2 / 20")
        self.assertEqual(model.snapshot().percent, 10)
        self.assertIsNone(model.snapshot().remaining)
        model.observe("RVM · CPU · 20 / 20")
        self.assertEqual(model.snapshot().percent, 99)
        model.finish()
        self.assertEqual(progress_caption(model.snapshot()), "100% · completed in 00:12")

    def test_graph_nodes_add_completed_work_and_account_for_training_and_fusion(self):
        model = JobProgress(clock=lambda: self.now)
        model.start_node("build_splats", 0, 2)
        model.observe(Message("Подготовка кадров для сплатов · {0}/{1}", 20, 40))
        self.assertEqual(model.snapshot().percent, 12)
        model.observe(Message("Обучение сплат-сцены · {0} · {1:,} шагов · {2} кадров", "Brush", 900, 40))
        model.observe(Message("Brush · шаг {0}", 180))
        self.assertEqual(model.snapshot().percent, 30)
        self.now = 2.
        model.observe(Message("Brush · шаг {0}", 360))
        state = model.snapshot()
        self.assertEqual((state.percent, state.remaining, state.stage_only), (35, 6., True))
        model.observe("gsplat · step 450/900 · 300 gaussians · loss 0.14")
        self.assertEqual(model.snapshot().percent, 37)
        model.start_node("reconstruct_mesh", 1, 2)
        self.assertEqual(model.snapshot().percent, 50)
        model.observe(Message("Рендер проходов из сплатов · {0} / {1}", 16, 16))
        self.assertEqual(model.snapshot().percent, 75)
        model.observe("Open3D · TSDF 8/16")
        self.assertEqual(model.snapshot().percent, 87)
        self.now = 4.
        model.observe("Open3D · TSDF 12/16")
        self.assertEqual(model.snapshot().remaining, 2.)
        model.observe("Open3D · UV 1024 px")
        self.assertIsNone(model.snapshot().remaining)
        model.cancel()
        model.observe("Open3D · TSDF 16/16")
        model.finish()
        self.assertTrue(model.snapshot().cancelling)
        self.assertLess(model.snapshot().percent, 100)

    def test_solver_uses_registration_counts_and_handles_unmeasured_adjustment(self):
        model = JobProgress("solve_camera", clock=lambda: self.now)
        collect = _registration_progress(model.observe, target=40)
        collect(_colmap_progress("feature_extraction.cc:270] Processed file [16/40]"))
        self.assertEqual(model.snapshot().percent, 10)
        collect(_colmap_progress("pairing.cc:562] Processing image [20/40]"))
        self.assertEqual(model.snapshot().percent, 37)
        collect(_colmap_progress("Registering image #4 (num_reg_frames=3)"))
        self.now = 2.
        collect(_colmap_progress("Registering image #12 (num_reg_frames=11)"))
        self.assertEqual(model.snapshot().percent, 56)
        self.assertTrue(model.snapshot().stage_only)
        self.assertAlmostEqual(model.snapshot().remaining, 7.25)
        collect(_colmap_progress("incremental_pipeline.cc:510] Global bundle adjustment"))
        self.assertIsNone(model.snapshot().remaining)
        collect(Message("Измерение ошибки репроекции в пикселях исходного кадра."))
        self.assertEqual(model.snapshot().percent, 75)
        self.assertIsNone(model.snapshot().remaining)

    def test_cached_dependencies_do_not_fabricate_initial_progress(self):
        model = JobProgress(clock=lambda: self.now)
        model.start_node("footage", 0, 3)
        model.start_node("tracking_mask", 1, 3)
        model.start_node("rvm_matte", 2, 3)
        self.assertIsNone(model.snapshot().percent)
        model.observe("RVM · CUDA · 4 / 20")
        self.assertEqual(model.snapshot().percent, 20)

    def test_sam_counts_frames_and_depth_inference_stays_unmeasured(self):
        matte = JobProgress(clock=lambda: self.now)
        matte.observe("SAM 3.1 · NVIDIA GeForce RTX 4070 Laptop GPU")
        self.assertIsNone(matte.snapshot().percent)
        matte.observe("SAM 3.1 · 8 / 32")
        self.assertEqual(matte.snapshot().percent, 25)
        matte.observe("SAM 3.1 · 39 / 32")
        self.assertEqual(matte.snapshot().percent, 25)

        depth = JobProgress("depth", clock=lambda: self.now)
        depth.observe("Video Depth Anything · 8 / 32")
        self.now = 3.
        depth.observe("Video Depth Anything · 16 / 32")
        self.assertEqual(depth.snapshot().remaining, 6.)
        depth.observe("Video Depth Anything · CUDA · 476 px")
        self.assertEqual(depth.snapshot().percent, 33)
        self.assertIsNone(depth.snapshot().remaining)


class JobProgressWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        settings = QSettings(str(Path(temporary.name) / "prefs.ini"), QSettings.Format.IniFormat)
        self.window = MainWindow(settings=settings)
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.show()
        self.addCleanup(self.window.close)

    def wait(self, ready):
        deadline = monotonic() + 5.
        while not ready() and monotonic() < deadline:
            self.app.processEvents()
            sleep(.004)
        self.assertTrue(ready())

    def test_keeps_status_text_and_only_completes_after_worker_success(self):
        window = self.window
        next_node, finish = Event(), Event()
        published = []

        def work(report, cancel):
            report(JobNode("plates", "export_plates", 0, 2))
            report(Message("Запись футажа · {0} / {1}", 7, 14))
            next_node.wait(5.)
            report(JobNode("depth", "exr_depth", 1, 2))
            report(Message("Запись Z-depth · {0} / {1}", 10, 10))
            finish.wait(5.)
            return "export"

        with patch.object(window, "_active_job_node") as active:
            window._start("Экспорт", work, published.append)
            try:
                self.wait(lambda: window.activity.value() == 25)
                self.assertEqual(window.status.text(), "Запись футажа · 7 / 14")
                self.assertIn("25%", window.job_progress_label.text())
                self.assertTrue(window._job_timer.isActive())
                window._change_language("en")
                self.assertEqual(window.status.text(), "Writing footage · 7 / 14")
                self.assertIn("elapsed", window.job_progress_label.toolTip())
                next_node.set()
                self.wait(lambda: window.activity.value() == 99)
                self.assertEqual(published, [])
            finally:
                next_node.set()
                finish.set()
                self.wait(lambda: window.threads is None)
            self.assertEqual([call.args for call in active.call_args_list], [("plates",), ("depth",), (None,)])
        self.assertEqual(published, ["export"])
        self.assertEqual(window.activity.value(), 100)
        self.assertIn("100% ·", window.job_progress_label.text())
        self.assertIn("100% · completed in", window.job_progress_label.toolTip())
        self.assertFalse(window._job_timer.isActive())
        self.assertTrue(window._job_completion_timer.isActive())

    def test_cancel_clears_progress_without_showing_completion(self):
        window = self.window

        def work(report, cancel):
            report(Message("Запись футажа · {0} / {1}", 3, 8))
            cancel.wait(5.)
            raise InterruptedError

        window._start("Экспорт", work, lambda _: self.fail("The canceled job published a result"))
        try:
            self.wait(lambda: window.activity.value() == 37)
            window._cancel()
            self.assertIn("Остановка", window.job_progress_label.toolTip())
        finally:
            if window.threads:
                window.threads[1].cancel.set()
                self.wait(lambda: window.threads is None)
        self.assertTrue(window.job_progress_label.isHidden())
        self.assertFalse(window._job_completion_timer.isActive())
