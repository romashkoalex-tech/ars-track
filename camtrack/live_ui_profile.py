"""Reload the per-user interface profile in a running Qt application."""

import logging
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, QTimer, Signal

from . import __version__
from .ui_profile import read_profile, set_live_profile, validate_profile


def live_profile_path():
    data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    directory = Path(data) if data else Path.home() / ".local" / "share"
    return directory / "ARS_Track" / f"ui-profile-{__version__}.json"


class LiveUiProfile(QObject):
    changed = Signal()

    def __init__(self, parent=None, *, path=None):
        super().__init__(parent)
        self.path = live_profile_path() if path is None else Path(path)
        self._revision = object()
        self._timer = QTimer(self, interval=250)
        self._timer.timeout.connect(self._check)
        self._check()
        self._timer.start()

    def _check(self):
        try:
            info = self.path.stat()
        except FileNotFoundError:
            revision = None
        except OSError:
            return
        else:
            revision = info.st_mtime_ns, info.st_size, info.st_ino
        if revision == self._revision:
            return

        try:
            profile = None if revision is None else read_profile(self.path)
            if profile is not None:
                validate_profile(profile)
        except OSError:
            # Windows can briefly lock a newly replaced file. Retry on the next tick.
            return
        except (ValueError, TypeError, RecursionError) as error:
            self._revision = revision
            logging.getLogger(__name__).warning("Could not apply the live interface profile: %s", error)
            return

        self._revision = revision
        if set_live_profile(profile):
            self.changed.emit()
