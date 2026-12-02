"""Exercise point authoring in the planar node's existing shot viewport."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from camtrack.node_graph import Graph, Link, Node, graph_path, load_graph, save_graph
from camtrack.project import create_project
from camtrack.workflow_window import WorkflowWindow

from qt_test_helpers import close_test_window


_CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
_COLORS = ("#8a2424", "#6ba13b", "#116ebf")


class PlanarPickerFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def open_editor(self, *, reference):
        temporary = TemporaryDirectory()
        self.addCleanup(self.clean_temporary, temporary)
        root = Path(temporary.name)
        project = create_project(root, "Planar reference")
        project.data.update(
            image_size=[320, 180],
            frames=[{"index": index, "file_name": f"{index:06d}.png", "time_seconds": index / 24}
                    for index in range(len(_COLORS))],
            workspace={"frame": 2, "node_preview": "plate", "node_preview_output": "image",
                       "node_preview_locked": True},
        )
        project.save()
        for index, color in enumerate(_COLORS):
            image = QImage(320, 180, QImage.Format.Format_RGB32)
            image.fill(QColor(color))
            image.setPixelColor(0, 0, QColor("#fcbe41"))
            self.assertTrue(image.save(str(project.frame_path(index))))

        graph = Graph((Node("plate", "footage", 0, 0),
                       Node("crop", "crop", 230, 0, {"x": 24, "y": 12, "width": 160, "height": 120}),
                       Node("plane", "planar_tracker", 460, 0, {"reference": reference})),
                      (Link("plate", "image", "crop", "image"), Link("crop", "image", "plane", "image")))
        save_graph(project, graph, workflow=True)
        settings = QSettings(str(root / "settings.ini"), QSettings.Format.IniFormat)
        settings.setValue("language", "en")
        with patch("camtrack.node_module_menu.modules_directory", return_value=root / "modules"):
            window = WorkflowWindow(settings=settings)
        self.addCleanup(close_test_window, window)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        self.app.setActiveWindow(window)
        self.assertTrue(window.open_project(project))
        editor = window.node_editor
        editor.canvas.select_node("plane")
        self.wait_for(lambda: not editor.plate.image.isNull(), "The pinned footage did not load.")
        self.assertEqual((editor._pinned, editor._pinned_output, editor._preview_locked), ("plate", "image", True))
        return window, editor, project

    @staticmethod
    def clean_temporary(temporary):
        for attempt in range(5):
            try:
                temporary.cleanup()
                return
            except OSError as error:
                if getattr(error, "winerror", None) != 145 or attempt == 4:
                    raise
                QTest.qWait(60)

    def wait_for(self, condition, message):
        deadline = monotonic() + 6
        while monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            QTest.qWait(12)
        self.fail(message)

    def begin_edit(self, editor, frame, *, corner=None):
        plate = editor.plate
        buttons = editor.properties.planar_pick_buttons
        self.assertEqual(set(buttons), set(_CORNERS))
        button = editor.planar_edit_button if corner is None else buttons[corner]
        self.assertTrue(button.isVisible() and button.isEnabled())
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.wait_for(lambda: editor.planar_editing and plate.source_size == (160, 120)
                      and (plate.image.width(), plate.image.height()) == (160, 120)
                      and plate.image.pixelColor(0, 0) == QColor(_COLORS[frame]),
                      "The connected crop did not appear in the shot viewport at the requested reference.")
        self.assertIs(editor.plate, plate)
        self.assertIsNone(self.app.activeModalWidget())
        self.assertEqual(editor.preview_label.text(), f"Plane Corners · Frame {frame + 1}")
        fields = editor.properties.controls
        columns = set()
        for index, (key, pick) in enumerate(buttons.items(), 1):
            x, y = (fields[f"{key}_{axis}"][2].geometry() for axis in "xy")
            self.assertEqual((x.x(), x.width()), (y.x(), y.width()))
            self.assertEqual((pick.width(), pick.height()), (28, 28))
            self.assertEqual(pick.text(), "")
            self.assertFalse(pick.icon().isNull())
            self.assertEqual(pick.accessibleName(), f"Pick Corner {index}")
            columns.add(pick.x())
        self.assertEqual(len(columns), 1)
        return plate

    @staticmethod
    def plate_position(plate, point):
        frame = plate._letterbox()
        width, height = plate.source_size
        x, y = point
        return QPoint(round(frame.x() + (.5 + (width - 1) * x / 100.) * frame.width() / width),
                      round(frame.y() + (.5 + (height - 1) * y / 100.) * frame.height() / height))

    @staticmethod
    def inspector_corners(editor):
        return {key: tuple(editor.properties.controls[f"{key}_{axis}"][2].value() for axis in "xy")
                for key in _CORNERS}

    def assert_corner_edit(self, previous, current, key, desired):
        for actual, expected in zip(current[key], desired, strict=True):
            self.assertAlmostEqual(actual, expected, delta=.65)
        self.assertEqual({name: value for name, value in current.items() if name != key},
                         {name: value for name, value in previous.items() if name != key})

    def click_corner(self, plate, point):
        position = self.plate_position(plate, point)
        self.assertTrue(plate.rect().contains(position))
        QTest.mouseClick(plate, Qt.MouseButton.LeftButton, pos=position)

    def choose_card(self, editor, ident):
        canvas = editor.canvas
        card = canvas._cards[ident]
        canvas.ensureVisible(card)
        position = canvas.mapFromScene(card.sceneBoundingRect().center())
        self.assertTrue(canvas.viewport().rect().contains(position))
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=position)
        self.assertEqual(canvas.selected_id, ident)

    def test_corner_button_and_drag_use_the_connected_reference_in_place(self):
        window, editor, project = self.open_editor(reference=2)
        self.assertEqual(window.slider.value(), 2)
        path = graph_path(project, workflow=True)
        original = editor.graph
        saved_before = path.read_bytes()
        undo_count = len(window._undo)
        pinned = editor._pinned, editor._pinned_output
        baseline = self.inspector_corners(editor)
        key, destination = "bottom_right", (71.5, 73.5)

        plate = self.begin_edit(editor, frame=1, corner=key)
        self.click_corner(plate, destination)
        draft = self.inspector_corners(editor)
        self.assert_corner_edit(baseline, draft, key, destination)
        self.assertIs(editor.graph, original)
        self.assertEqual(path.read_bytes(), saved_before)
        self.assertEqual(len(window._undo), undo_count)

        self.assertTrue(editor.planar_tools.undo.isEnabled())
        QTest.mouseClick(editor.planar_tools.undo, Qt.MouseButton.LeftButton)
        self.assertEqual(self.inspector_corners(editor), baseline)
        self.assertIs(editor.graph, original)
        plate = self.begin_edit(editor, frame=1, corner=key)
        self.click_corner(plate, destination)
        draft = self.inspector_corners(editor)
        self.assertTrue(editor.planar_tools.apply.isEnabled())
        QTest.mouseClick(editor.planar_tools.apply, Qt.MouseButton.LeftButton)
        self.wait_for(lambda: not editor.planar_editing and plate.source_size == (320, 180),
                      "Applying did not restore the pinned preview.")
        saved = load_graph(project, workflow=True).node("plane").params
        self.assertEqual(saved["reference"], 2)
        self.assertEqual(tuple(saved[f"{key}_{axis}"] for axis in "xy"), draft[key])
        self.assertEqual(editor.canvas.selected_id, "plane")
        self.assertEqual((editor._pinned, editor._pinned_output), pinned)
        self.assertTrue(editor._preview_locked)
        self.assertEqual(len(window._undo), undo_count + 1)

        key, destination = "top_left", (29., 24.5)
        plate = self.begin_edit(editor, frame=1)
        source = self.plate_position(plate, draft[key])
        target = self.plate_position(plate, destination)
        QTest.mousePress(plate, Qt.MouseButton.LeftButton, pos=source)
        QTest.mouseMove(plate, target)
        QTest.mouseRelease(plate, Qt.MouseButton.LeftButton, pos=target)
        moved = self.inspector_corners(editor)
        self.assert_corner_edit(draft, moved, key, destination)
        self.assertEqual(load_graph(project, workflow=True).node("plane").params, saved)
        QTest.mouseClick(editor.planar_tools.apply, Qt.MouseButton.LeftButton)
        self.wait_for(lambda: not editor.planar_editing, "Dragging was not applied.")
        updated = load_graph(project, workflow=True).node("plane").params
        self.assertEqual(tuple(updated[f"{key}_{axis}"] for axis in "xy"), moved[key])
        self.assertEqual((editor._pinned, editor._pinned_output), pinned)
        self.assertTrue(editor._preview_locked)
        self.assertEqual(len(window._undo), undo_count + 2)
        window.undo_action.trigger()
        self.assertEqual(editor.graph.node("plane").params, saved)
        window.undo_action.trigger()
        self.assertEqual(editor.graph.node("plane").params, original.node("plane").params)

    def test_default_reference_uses_current_frame_and_cancellations_restore_draft(self):
        window, editor, project = self.open_editor(reference=0)
        path = graph_path(project, workflow=True)
        original = editor.graph
        saved_before = path.read_bytes()
        baseline = self.inspector_corners(editor)
        undo_count = len(window._undo)
        pinned = editor._pinned, editor._pinned_output
        key, destination = "bottom_left", (27., 71.)

        plate = self.begin_edit(editor, frame=2, corner=key)
        self.click_corner(plate, destination)
        self.assert_corner_edit(baseline, self.inspector_corners(editor), key, destination)
        plate.setFocus()
        QTest.keyClick(plate, Qt.Key.Key_Escape)
        self.wait_for(lambda: not editor.planar_editing, "Escape did not cancel the draft.")
        self.wait_for(lambda: plate.source_size == (320, 180), "Cancellation did not restore the pinned preview.")
        self.assertEqual(self.inspector_corners(editor), baseline)

        plate = self.begin_edit(editor, frame=2, corner=key)
        self.click_corner(plate, destination)
        self.choose_card(editor, "plate")
        self.wait_for(lambda: not editor.planar_editing, "Selecting another node did not cancel the draft.")
        self.choose_card(editor, "plane")
        self.assertEqual(self.inspector_corners(editor), baseline)

        self.begin_edit(editor, frame=2, corner=key)
        QTest.mouseClick(editor.planar_tools.clear, Qt.MouseButton.LeftButton)
        self.assertFalse(editor.planar_tools.apply.isEnabled())
        QTest.mouseClick(editor.planar_tools.cancel, Qt.MouseButton.LeftButton)
        self.wait_for(lambda: not editor.planar_editing, "The toolbar did not cancel the draft.")
        self.assertEqual(self.inspector_corners(editor), baseline)
        self.assertIs(editor.graph, original)
        self.assertEqual(path.read_bytes(), saved_before)
        self.assertEqual((editor._pinned, editor._pinned_output), pinned)
        self.assertTrue(editor._preview_locked)
        self.assertEqual(len(window._undo), undo_count)
