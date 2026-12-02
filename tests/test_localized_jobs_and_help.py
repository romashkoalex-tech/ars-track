from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication

import camtrack
from qt_test_helpers import close_test_window

from camtrack import GUIDE_VERSION, guide_path
from camtrack.i18n import Message, error_text, set_language
from camtrack.matte_edit import AlphaSettings
from camtrack.solver import _colmap_progress
from camtrack.splats import _run_process
from camtrack.workflow_window import WorkflowWindow


class LocalizedJobTest(unittest.TestCase):
    def tearDown(self):
        set_language("ru")

    def test_colmap_progress_and_nested_validation_retranslate(self):
        en = "Detecting SIFT features · frame 17 of 42"
        ru = "Поиск SIFT-точек · кадр 17 из 42"
        set_language("en")
        line = _colmap_progress("I0718 feature_extraction.cc:270] Processed file [17/42]")
        self.assertEqual(line.render(), en)
        self.assertIsNone(_colmap_progress("GL vendor diagnostics"))
        with self.assertRaises(ValueError) as error:
            AlphaSettings(feather=-3)
        wrapped = Message("Данные матте в проекте повреждены. {0}", error.exception)
        self.assertIn("Alpha settings", wrapped.render())
        set_language("ru")
        self.assertEqual(line.render(), ru)
        self.assertIn("Настройки альфы", wrapped.render())

    def test_isolated_worker_errors_recover_source_and_leave_filenames_intact(self):
        with TemporaryDirectory() as td:
            folder = Path(td)
            project_root = Path(camtrack.__file__).resolve().parents[1]
            script = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from camtrack.worker_messages import run_worker
from camtrack.i18n import Message

def run(path):
    raise ValueError(Message("Не удалось прочитать кадр «{0}».", path.name))

run_worker(run, Path("City_{1}.png"))
"""
            command = [sys.executable, "-X", "utf8", "-c", script, str(project_root)]
            progress = []
            with self.assertRaises(RuntimeError) as error:
                _run_process(command, folder, folder / "worker.log", None, progress.append)
            message = error_text(error.exception)
            self.assertIsInstance(message, Message)
            set_language("ru")
            self.assertIn("Не удалось прочитать кадр «City_{1}.png».", message.render())
            set_language("en")
            self.assertIn("Cannot read plate frame “City_{1}.png”.", message.render())
            self.assertEqual(progress, [])
            self.assertIn("Traceback", (folder / "worker.log").read_text(encoding="utf-8"))

    @unittest.skipUnless(sys.platform == "win32", "Windows virtual environment launcher")
    def test_cancellation_releases_log_inherited_by_worker_child(self):
        with TemporaryDirectory() as td:
            folder = Path(td)
            cancel = Event()
            launcher = "import subprocess, sys; subprocess.call([sys.executable, '-c', sys.argv[1]])"
            child = "import time; print('step 1', flush=True); time.sleep(15)"
            command = [sys.executable, "-X", "utf8", "-c", launcher, child]
            log = folder / "worker.log"
            with self.assertRaises(InterruptedError):
                _run_process(command, folder, log, cancel, lambda _: cancel.set())
            self.assertIn("step 1", log.read_text(encoding="utf-8"))
            log.unlink()


class GuideMenuTest(unittest.TestCase):
    def test_f1_opens_the_bundled_offline_edition(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as td:
            settings = QSettings(str(Path(td) / "prefs.ini"), QSettings.Format.IniFormat)
            window = WorkflowWindow(settings=settings)
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            try:
                for lang, label in (("ru", "Руководство пользователя"), ("en", "User guide"), ("ru", "Руководство пользователя")):
                    window._change_language(lang)
                    path = guide_path(lang)
                    self.assertEqual(path.name, f"ARS_Track_{GUIDE_VERSION}_User_Guide_{lang.upper()}.pdf")
                    self.assertTrue(path.is_file())
                    self.assertEqual(window.guide_action.text(), label)
                    self.assertEqual(window.guide_action.shortcut().toString(), "F1")
                    with patch("camtrack.gui.QDesktopServices.openUrl", return_value=True) as opened:
                        window.guide_action.trigger()
                        self.assertEqual(Path(opened.call_args.args[0].toLocalFile()).resolve(), path)
            finally:
                close_test_window(window)
                window.deleteLater()
                app.processEvents()
