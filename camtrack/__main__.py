from __future__ import annotations

import argparse
from pathlib import Path
import sys

from . import APP_ICON, APP_NAME, __version__


def main() -> int:
    parser = argparse.ArgumentParser(prog=APP_NAME)
    parser.add_argument("project", type=Path, nargs="?", help="project.json or its containing folder")
    parser.add_argument("--projects", type=Path, help="Folder for newly imported shots")
    parser.add_argument("--version", action="version", version=__version__)
    options = parser.parse_args()
    if sys.platform == "win32":
        from ctypes import windll
        windll.shell32.SetCurrentProcessExplicitAppUserModelID("flatline.ARS_Track")

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox

    from .i18n import error_text, tr
    from .interface import InterfacePreferences, apply_language
    from .live_ui_profile import LiveUiProfile
    from .splash import StartupSplash

    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(QIcon(str(APP_ICON)))
    app.setApplicationVersion(__version__)
    live_profile = LiveUiProfile(app)
    preferences = InterfacePreferences()
    apply_language(app, preferences.language)
    splash = StartupSplash()
    splash.set_stage(tr("Загрузка инструментов"))

    from .project import ShotProject
    from .workflow_window import WorkflowWindow

    splash.set_stage(tr("Подготовка рабочего пространства"))
    window = WorkflowWindow(options.projects, settings=preferences.store)
    live_profile.changed.connect(window.refresh_interface_profile)
    project_error = None
    if options.project:
        splash.set_stage(tr("Открытие проекта"))
        try:
            window.open_project(ShotProject.open(options.project))
        except (OSError, ValueError, KeyError) as exc:
            project_error = error_text(exc)
    window.show()
    splash.finish(window)
    splash.deleteLater()
    if project_error is not None:
        QMessageBox.warning(window, tr("Открытие проекта"), project_error)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
