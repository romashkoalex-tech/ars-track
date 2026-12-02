"""Exercise the cold GUI entry point and the two windowless CLI actions."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from camtrack import __version__
from camtrack.translations import ENGLISH


def observe_startup():
    from PySide6.QtCore import QSettings, QTimer
    from PySide6.QtWidgets import QMessageBox

    from camtrack.__main__ import main
    from camtrack.interface import InterfacePreferences
    from camtrack.splash import StartupSplash
    from tests.qt_test_helpers import close_test_window

    settings_dir, language = sys.argv[1:3]
    del sys.argv[1:3]
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, settings_dir)
    if language == "en":
        preferences = InterfacePreferences()
        preferences.save("language", "en")
        preferences.save("theme", "light")
    events = []

    class ObservedSplash(StartupSplash):
        def set_stage(self, message):
            super().set_stage(message)
            events.append(["stage", message, self.isVisible(), "camtrack.workflow_window" in sys.modules,
                           "camtrack.project" in sys.modules])

        def finish(self, window):
            super().finish(window)
            title = window.project.data["title"] if window.project else None
            events.append(["ready", window.isVisible(), self.isVisible(), title,
                           window.preferences.language, window.preferences.theme])
            QTimer.singleShot(0, lambda: close_test_window(window))

    def warning(window, title, message):
        events.append(["warning", window.isVisible(), title, message])
        return QMessageBox.StandardButton.Ok

    with patch("camtrack.splash.StartupSplash", ObservedSplash), patch.object(QMessageBox, "warning", warning):
        result = main()
    print(json.dumps(events))
    raise SystemExit(result)


class StartupTest(unittest.TestCase):
    def run_python(self, *args):
        result = subprocess.run([sys.executable, "-X", "utf8", *args], cwd=Path(__file__).resolve().parents[1],
                                env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, capture_output=True,
                                encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def test_cli_help_and_version_without_qt_or_site_packages(self):
        self.assertEqual(self.run_python("-S", "-m", "camtrack", "--version"), __version__)
        self.assertIn("--projects", self.run_python("-S", "-m", "camtrack", "--help"))

    def test_cold_start_and_command_line_project(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            good = root / "city" / "project.json"
            good.parent.mkdir()
            good.write_text(json.dumps(dict(version=1, title="City", fps="24/1", frames=[], image_size=[1, 1])),
                            encoding="utf-8")
            damaged = root / "damaged.json"
            damaged.write_text("{}", encoding="utf-8")
            for path, language, theme, title in ((None, "ru", "dark", None), (good, "en", "light", "City"),
                                                  (damaged, "en", "light", None)):
                with self.subTest(project=path):
                    settings = temporary if path is None else str(path.parent / "preferences")
                    command = "from tests.test_startup import observe_startup; observe_startup()"
                    args = [str(path)] if path is not None else []
                    events = json.loads(self.run_python("-c", command, settings, language, *args))
                    stages = ["Загрузка инструментов", "Подготовка рабочего пространства"]
                    if path is not None:
                        stages.append("Открытие проекта")
                    expected = []
                    for index, stage in enumerate(stages):
                        label = ENGLISH[stage] if language == "en" else stage
                        expected.append(["stage", label, True, index > 0, index > 0])
                    expected.append(["ready", True, False, title, language, theme])
                    if path == damaged:
                        expected.append(["warning", True, ENGLISH["Открытие проекта"],
                                         ENGLISH["Файл проекта имеет неизвестный или повреждённый формат."]])
                    self.assertEqual(events, expected)
