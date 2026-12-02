from unittest.mock import patch

from PySide6.QtWidgets import QMessageBox


def discard_workspace(window):
    """Use when the test leaves a project without checking confirmation UI."""
    return patch.object(window, "_confirm_project_save", return_value=QMessageBox.StandardButton.Discard)


def close_test_window(window):
    with discard_workspace(window):
        window.close()
