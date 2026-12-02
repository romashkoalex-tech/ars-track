"""Exercise in-place node tools through the main graph window."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np
import cv2
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSettings, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from qt_test_helpers import close_test_window

from camtrack.graph_runtime import GraphRunner
from camtrack.graph_types import Context
from camtrack.matte import MatteTake, load_mattes, matte_path, matte_root
from camtrack.project import ShotProject, check_cancel
from camtrack.workflow_window import WorkflowWindow


class InlineNodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        frames = [dict(index=i, time_seconds=i / 24., file_name=f"{i:06d}.png") for i in range(4)]
        self.project = ShotProject(root / "shot", dict(version=1, title="Inline graph", fps="24", frames=frames,
                                                      image_size=[192, 108]))
        self.project.frames_dir.mkdir(parents=True)
        for index in range(len(frames)):
            image = QImage(192, 108, QImage.Format.Format_RGB32)
            image.fill(QColor("#567485"))
            self.assertTrue(image.save(str(self.project.frame_path(index))))
        self.project.save()
        self.window = WorkflowWindow(settings=QSettings(str(root / "prefs.ini"), QSettings.Format.IniFormat))
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.errors = []
        self.window._problem = self.errors.append
        self.window.show()
        QApplication.setActiveWindow(self.window)
        self.addCleanup(close_test_window, self.window)
        self.window.open_project(self.project)
        self.editor = self.window.node_editor

    def wait_for(self, condition):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            self.app.processEvents()
            self.assertFalse(self.errors, self.errors)
            if condition():
                return
            time.sleep(.005)
        self.fail(self.editor.inspector_note.text() or self.window.status.text())

    def add(self, kind):
        self.editor.canvas.add_node(kind, connect=False)
        return self.editor.canvas.selected_id

    def select_inline(self, ident):
        self.editor.canvas.select_node(ident)
        self.wait_for(lambda: self.window.threads is None and self.editor.inline_workbench is not None
                      and self.editor.inline_workbench.node_id == ident)
        edit = self.editor.inline_workbench
        self.assertIs(self.editor.preview_stack.currentWidget(), edit.preview)
        self.assertTrue(self.editor.inline_host.isAncestorOf(edit.tool_panel))
        self.assertTrue(self.editor.canvas.isVisible())
        return edit

    def test_mask_paint_transport_history_pin_and_drop(self):
        footage, mask = self.add("footage"), self.add("tracking_mask")
        self.assertTrue(self.editor.commit_graph(self.editor.graph.connect(footage, "image", mask, "image")))
        with patch.object(self.window, "_import_dropped") as dropped:
            edit = self.select_inline(mask)
            edit.plate.video_dropped.emit(Path("new.mov"))
            dropped.assert_called_once_with(Path("new.mov"))
        self.window.slider.setValue(2)
        self.wait_for(lambda: edit._displayed_index == 2)
        edit.plate.setFocus()
        self.app.processEvents()
        self.assertTrue(self.window._inline_has_focus)
        pos = edit.plate._letterbox().center().toPoint()
        QTest.mouseClick(edit.plate, Qt.MouseButton.LeftButton, pos=pos)
        self.assertTrue(np.any(edit.project.load_mask(2) == 0))
        self.assertFalse(self.project.mask_path(2).exists())
        QTest.keyClick(edit.plate, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.assertFalse(edit.project.mask_path(2).exists())
        QTest.keyClick(edit.plate, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
        self.assertTrue(edit.project.mask_path(2).exists())
        self.editor.pin(footage)
        self.assertFalse(self.editor.inline_visible)
        self.assertTrue(edit.tool_panel.isVisible())
        canvas = self.editor.canvas
        canvas.fit_graph()
        pos = canvas.mapFromScene(canvas._cards[mask].sceneBoundingRect().center())
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        self.assertFalse(self.editor.inline_visible)
        self.assertTrue(self.editor.inline_view.isVisible())
        self.editor.inline_view.click()
        self.assertTrue(self.editor.inline_visible)
        self.assertEqual(canvas.selected_id, mask)
        self.assertEqual(edit.slider.value(), 2)
        self.editor.inline_view.click()
        self.assertFalse(self.editor.inline_visible)
        self.assertEqual(self.editor._pinned, footage)
        canvas.select_node(footage)
        self.wait_for(lambda: self.editor.inline_workbench is None)
        canvas.select_node(mask)
        self.app.processEvents()
        self.assertIsNone(self.editor.inline_workbench)
        self.assertIsNone(self.window.threads)
        self.editor.inline_view.click()
        self.wait_for(lambda: self.editor.inline_visible)
        self.assertEqual(self.editor._pinned, footage)

    def test_matte_settings_and_points_stay_scoped(self):
        footage, matte = self.add("footage"), self.add("matte")
        self.assertFalse(self.editor.properties.controls["refine"][2].isHidden())
        self.assertTrue(self.editor.inline_host.isHidden())
        self.assertTrue(self.editor.commit_graph(self.editor.graph.connect(footage, "image", matte, "image")))
        edit = self.select_inline(matte)
        with patch("camtrack.gui.QInputDialog.getText", return_value=("Subject", True)):
            edit.matte_panel.add.click()
        self.assertTrue(edit.plate.matte_picking)
        edit.plate.matte_point.emit(50., 25., True)
        edit.matte_panel.refine.setChecked(True)
        edit.matte_panel.edge_width.setValue(155)
        node = self.editor.graph.node(matte)
        self.assertEqual(node.params["edge_width"], 155)
        self.assertTrue(node.params["refine"])
        obj, = load_mattes(edit.project)
        self.assertEqual(node.params["object_id"], obj.id)
        self.assertEqual(tuple(obj.points), (0,))
        self.assertEqual(load_mattes(self.project), [])
        self.assertTrue(self.editor.properties.controls["refine"][2].isHidden())
        edit.matte_panel.edge_width.setFocus()
        self.app.processEvents()
        self.assertTrue(self.window._inline_has_focus)
        old_panel = edit.matte_panel
        self.editor.canvas.select_node(footage)
        self.wait_for(lambda: self.editor.inline_workbench is None)
        edit = self.select_inline(matte)
        self.assertIsNot(edit.matte_panel, old_panel)
        self.window.undo_action.trigger()
        self.assertNotEqual(self.editor.graph.node(matte).params["edge_width"], 155)
        self.window.redo_action.trigger()
        self.assertEqual(edit.matte_panel.edge_width.value(), 155)
        self.assertIsNotNone(self.editor.graph.source(matte, "image"))

    def test_sam31_node_renders_text_without_points_and_discards_stale_takes(self):
        footage, matte, sam31, inverted = (self.add(kind) for kind in ("footage", "matte", "sam31_matte", "invert_matte"))
        graph = (self.editor.graph.connect(footage, "image", matte, "image")
                 .connect(footage, "image", sam31, "image")
                 .connect(sam31, "alpha", inverted, "alpha").edit(sam31, text_prompt="  person  "))
        self.assertTrue(self.editor.commit_graph(graph))

        def render(project, obj, bounds, **options):
            self.assertEqual(bounds, (0, 3))
            self.assertFalse(obj.points)
            self.assertEqual((options["engine"], options["text_prompt"]), ("sam31", "person"))
            take = MatteTake("a" * 32, *bounds, obj.signature(*bounds), False)
            result = replace(obj, take=take)
            png = cv2.imencode(".png", np.full((108, 192), 65535, np.uint16))[1].tobytes()
            for index in range(bounds[0], bounds[1] + 1):
                path = matte_path(matte_root(project), result, index)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(png)
            return result

        with patch("camtrack.gui.matte_runtime", return_value=("python", "checkpoint")) as runtime:
            edit = self.select_inline(sam31)
            panel = edit.matte_panel
            with patch("camtrack.gui.QInputDialog.getText", return_value=("Person", True)):
                panel.add.click()
            self.assertFalse(edit.plate.matte_picking)
            self.assertTrue(panel.propagate.isEnabled())
            with patch("camtrack.gui.render_matte", side_effect=render) as worker:
                panel.propagate.click()
                self.wait_for(lambda: self.window.threads is None and edit._selected_matte().take is not None)
                worker.assert_called_once()
            runtime.assert_any_call("sam31")
            evaluated = GraphRunner(Context(self.project, self.editor.graph)).evaluate(inverted)
            np.testing.assert_equal(evaluated.sample(0).pixels, 0.)

            changed = self.editor.graph.edit(sam31, text_prompt="car")
            self.assertTrue(self.editor.commit_graph(changed))
            self.wait_for(lambda: not edit._matte_take_current(edit._selected_matte()))
            self.assertTrue(edit.plate.matte_layer.isNull())
            with self.assertRaises(ValueError):
                GraphRunner(Context(self.project, changed)).evaluate(inverted)

            self.assertTrue(self.editor.commit_graph(changed.edit(sam31, text_prompt="")))
            self.wait_for(lambda: edit.plate.matte_picking or panel.pick.isEnabled())
            panel.pick.setChecked(True)
            edit.plate.matte_point.emit(40., 27., True)
            self.assertTrue(panel.propagate.isEnabled())
            self.assertFalse(load_mattes(self.select_inline(matte).project))

    def test_tracking_mask_histories_survive_switch_and_graph_delete_undo(self):
        footage, first, second = (self.add(kind) for kind in ("footage", "tracking_mask", "tracking_mask"))
        graph = self.editor.graph.connect(footage, "image", first, "image").connect(footage, "image", second, "image")
        self.assertTrue(self.editor.commit_graph(graph))
        tool = self.select_inline(first)
        preview, plate = tool.preview, tool.plate
        self.assertIs(tool.slider, self.window.slider)
        self.assertIsNone(preview.scene)
        plate.zoom_by(1.4)
        zoom = plate._manual_scale
        start = plate._letterbox().center().toPoint()
        plate.setFocus()
        QTest.mousePress(plate, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(plate, start + QPoint(12, 0))
        QTest.mouseRelease(plate, Qt.MouseButton.LeftButton, pos=start + QPoint(25, 0))
        first_path = tool.project.mask_path(0)
        original = first_path.read_bytes()
        panel = tool.tool_panel
        other = self.select_inline(second)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(isValid(panel))
        self.assertFalse(isValid(tool))
        self.assertIs(other.preview, preview)
        self.assertIs(other.plate, plate)
        self.assertEqual(plate._manual_scale, zoom)
        self.assertEqual((len(other._undo), len(other._redo)), (0, 0))
        self.assertIsNone(plate.mask)
        second_path = other.project.mask_path(0)
        QTest.mouseClick(plate, Qt.MouseButton.LeftButton, pos=start - QPoint(31, 0))
        self.assertTrue(second_path.is_file())
        self.assertEqual(first_path.read_bytes(), original)
        self.select_inline(first)
        self.window.undo_action.trigger()
        self.assertFalse(first_path.is_file())
        self.assertTrue(second_path.is_file())
        self.select_inline(second)
        self.assertTrue(self.editor.commit_graph(graph.remove([first])))
        self.window.undo_action.trigger()
        self.assertEqual(self.editor.graph, graph)
        self.select_inline(first)
        self.assertTrue(self.window.redo_action.isEnabled())
        self.window.redo_action.trigger()
        self.assertEqual(first_path.read_bytes(), original)

    def test_history_is_invalidated_by_another_input_range_and_project_close(self):
        footage, trim, mask = (self.add(kind) for kind in ("footage", "clip_range", "tracking_mask"))
        graph = self.editor.graph.connect(footage, "image", trim, "image").connect(trim, "image", mask, "image")
        self.assertTrue(self.editor.commit_graph(graph))
        tool = self.select_inline(mask)
        QTest.mouseClick(tool.plate, Qt.MouseButton.LeftButton, pos=tool.plate._letterbox().center().toPoint())
        self.assertTrue(tool._undo)
        self.assertTrue(self.editor.commit_graph(graph.edit(trim, last=3)))
        self.wait_for(lambda: self.window.threads is None and self.editor.inline_workbench is not None
                      and self.editor.inline_workbench is not tool)
        replaced = self.editor.inline_workbench
        self.assertFalse(replaced._undo or replaced._redo)
        self.assertEqual(replaced.project.tracking_range, (0, 2))
        view = replaced.preview
        self.window._reset_project()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIsNone(self.editor.inline_workbench)
        self.assertFalse(self.window._inline_histories)
        self.assertFalse(isValid(view))

    def test_matte_add_region_accepts_zoomed_strokes_and_brush_without_losing_ready_alpha(self):
        footage, matte = self.add("footage"), self.add("matte")
        self.assertTrue(self.editor.commit_graph(self.editor.graph.connect(footage, "image", matte, "image")))
        edit = self.select_inline(matte)
        panel, view = edit.matte_panel, edit.plate
        with patch("camtrack.gui.QInputDialog.getText", return_value=("Subject", True)):
            panel.add.click()
        view.matte_point.emit(32, 35, True)
        original, = load_mattes(edit.project)
        take = MatteTake("1" * 32, 0, 3, original.signature(0, 3), False)
        original = replace(original, take=take)
        mask = np.zeros((108, 192), np.uint16)
        mask[:, :64] = 65535
        encoded = cv2.imencode(".png", mask)[1].tobytes()
        for index in range(4):
            image = matte_path(matte_root(edit.project), original, index)
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(encoded)
        self.assertTrue(edit._replace_matte(original))
        self.wait_for(lambda: not view.matte_layer.isNull())
        self.assertTrue(panel.add_region.isVisible())

        view.zoom_by(2)
        pan_start = view.rect().center()
        QTest.mousePress(view, Qt.MouseButton.MiddleButton, pos=pan_start)
        QTest.mouseMove(view, pan_start + QPoint(23, 11))
        QTest.mouseRelease(view, Qt.MouseButton.MiddleButton, pos=pan_start + QPoint(23, 11))
        original_overlay = view.matte_layer.cacheKey()

        def select_tool(name):
            index = panel.prompt_tool.findData(name)
            panel.prompt_tool.setCurrentIndex(index)
            panel.prompt_tool.activated.emit(index)

        def draw(button, coords):
            rect = view._letterbox()
            first, middle, last = (view._plot(rect, x + .5, y + .5).toPoint() for x, y in coords)
            QTest.mousePress(view, button, pos=first)
            QTest.mouseMove(view, middle)
            QTest.mouseRelease(view, button, pos=last)

        panel.add_region.click()
        pending, = load_mattes(edit.project)
        self.assertTrue(pending.adding_region and pending.matches(0, 3))
        self.assertEqual(pending.take, take)
        self.assertEqual(view.matte_points, ())
        select_tool("stroke")
        self.assertTrue(panel.prompt_radius.isHidden())
        draw(Qt.MouseButton.LeftButton, ((88, 51), (100, 54), (115, 56)))
        select_tool("brush")
        self.assertFalse(panel.prompt_radius.isHidden())
        panel.prompt_radius.setValue(19)
        draw(Qt.MouseButton.RightButton, ((104, 61), (115, 66), (122, 73)))
        pending, = load_mattes(edit.project)
        foreground, background = pending.prompt_strokes[0]
        self.assertEqual((foreground.mode, foreground.radius, foreground.positive), ("stroke", 0, True))
        self.assertEqual((background.mode, background.radius, background.positive), ("brush", 19, False))
        for actual, expected in zip(foreground.points[-1], (115, 56)):
            self.assertLessEqual(abs(actual - expected), 1)
        self.assertTrue(panel.preview.isEnabled())
        self.assertEqual(view.matte_layer.cacheKey(), original_overlay)
        self.assertEqual((len(view.matte_strokes), pending.take), (2, take))
        self.assertEqual(load_mattes(self.project), [])

        mask[:, 96:] = 65535
        preview = cv2.imencode(".png", mask)[1].tobytes()
        with patch("camtrack.gui.render_matte", return_value=preview) as render:
            panel.preview.click()
            self.wait_for(lambda: self.window.threads is None and edit.matte_draft is not None)
        self.assertTrue(render.call_args.kwargs["preview"])
        self.assertEqual(render.call_args.args[1], pending)
        self.assertGreater(view.matte_layer.pixelColor(123, 51).alpha(), 0)
        panel.cancel_region.click()
        self.assertEqual(load_mattes(edit.project), [original])
        self.wait_for(lambda: not view.matte_layer.isNull())
        self.assertEqual(view.matte_layer.pixelColor(123, 51).alpha(), 0)
        panel.prompt_tool.setFocus()
        self.app.processEvents()
        self.window.undo_action.trigger()
        self.assertEqual(load_mattes(edit.project), [pending])

    def test_delayed_alpha_never_overlays_a_different_frame_and_still_recovers_quality(self):
        footage, matte = self.add("footage"), self.add("matte")
        self.assertTrue(self.editor.commit_graph(self.editor.graph.connect(footage, "image", matte, "image")))
        edit = self.select_inline(matte)
        panel, view = edit.matte_panel, edit.plate
        with patch("camtrack.gui.QInputDialog.getText", return_value=("Subject", True)):
            panel.add.click()
        view.matte_point.emit(32, 35, True)
        original, = load_mattes(edit.project)
        take = MatteTake("2" * 32, 0, 3, original.signature(0, 3), False)
        started, release_old, next_started, release_next = Event(), Event(), Event(), Event()
        self.addCleanup(release_old.set)
        self.addCleanup(release_next.set)

        def render(processor, obj, index, max_side, original):
            if index == 0:
                started.set()
                release_old.wait(4)
                return np.full((108, 192), 65535, np.uint16)
            if max_side == 96:
                next_started.set()
                release_next.wait(4)
                return np.full((54, 96), 24000, np.uint16)
            return np.full((108, 192), 24000, np.uint16)

        with patch("camtrack.gui._MATTE_PLAYBACK_EDGE", 96), patch("camtrack.matte_edit.MatteProcessor.render", render):
            self.assertTrue(edit._replace_matte(replace(original, take=take)))
            self.wait_for(started.is_set)
            self.window.slider.setSliderDown(True)
            self.window._seek(2)
            self.wait_for(lambda: edit._displayed_index == 2)
            release_old.set()
            self.wait_for(next_started.is_set)
            self.assertTrue(view.matte_layer.isNull())
            release_next.set()
            self.wait_for(lambda: view.matte_layer.width() == 96)
            self.assertLess(view.matte_layer.pixelColor(30, 20).alpha(), 60)
            self.window.slider.setSliderDown(False)
            self.wait_for(lambda: view.matte_layer.width() == 192)

    def test_scene_tools_update_same_workspace_and_graph_values(self):
        frames = [dict(frame, world_from_camera=np.eye(4).tolist(), camera_id=1, observations=[[1, 96, 54, .2]])
                  for frame in self.project.tracking_frames()]
        self.project.save_solution({"solve_token": "inline-camera", "image_size": [192, 108],
                                    "frames": frames, "points": [{"id": 1, "xyz": [0., 0., 3.],
                                                                  "rgb": [200, 200, 200], "track_length": 4}],
                                    "cameras": {"1": {"model": "SIMPLE_PINHOLE", "width": 192, "height": 108,
                                                      "params": [124., 96., 54.]}},
                                    "summary": {"registered_frames": 4, "total_frames": 4}})
        footage, camera = self.add("footage"), self.add("project_camera")
        alignment, primitives = self.add("align_scene"), self.add("primitives")
        graph = self.editor.graph.connect(footage, "image", camera, "image").connect(camera, "camera", alignment, "camera")
        graph = graph.connect(alignment, "camera", primitives, "camera")
        self.assertTrue(self.editor.commit_graph(graph))
        edit = self.select_inline(alignment)
        self.assertTrue(self.editor.inline_host.isAncestorOf(edit.scene_panel))
        self.assertEqual(edit.view_tabs.currentIndex(), 2)
        self.assertTrue(edit.view_tabs.tabBar().isHidden())
        for mode, index in (("image", 0), ("split_scene", 2)):
            layout = edit.preview.plate.layout_menu
            next(action for action in layout.actions() if action.data() == mode).trigger()
            self.assertTrue(self.editor.inline_visible)
            self.assertEqual(edit.view_tabs.currentIndex(), index)
        edit.scene_panel.pick("origin")
        edit.plate.track_chosen.emit(1, "reference")
        edit.scene_panel.apply_button.click()
        self.assertIsNotNone(edit.alignment)
        primitive_tool = self.select_inline(primitives)
        self.assertIs(primitive_tool.scene_view, edit.scene_view)
        self.assertTrue(self.editor.inline_host.isAncestorOf(primitive_tool.cube_panel))
        primitive_tool.cube_panel.add.click()
        value = GraphRunner(Context(self.project, graph)).evaluate(primitives)
        self.assertEqual(len(value.cubes), 1)
        self.assertIsNotNone(value.alignment)
        self.assertNotIn("scene_alignment", self.project.data)
        self.assertNotIn("test_cubes", self.project.data)
        edit = self.select_inline(alignment)
        self.window.undo_action.trigger()
        self.assertIsNone(edit.alignment)
        value = GraphRunner(Context(self.project, graph)).evaluate(primitives)
        self.assertEqual(len(value.cubes), 1)
        self.assertIsNone(value.alignment)
        self.window.redo_action.trigger()
        self.assertIsNotNone(edit.alignment)
        inline_scene = edit.scene_view
        inline_scene.point_menu.size.setValue(13)
        self.window.save_action.trigger()
        self.window.open_project(ShotProject.open(self.project.directory))
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(isValid(inline_scene))
        self.window.open_project(ShotProject.open(self.project.directory))
        reopened = self.select_inline(alignment)
        self.assertTrue(isValid(reopened.scene_view))
        self.assertEqual(reopened.scene_view.cloud_point_style()["size_px"], 13)

    def test_conditional_schema_and_inline_job_cancellation(self):
        footage, tracks = self.add("footage"), self.add("tracks")
        solve = self.add("solve_camera")
        quality = self.editor.properties.controls["quality"][2]
        self.assertTrue(quality.isHidden())
        graph = self.editor.graph.edit(solve, profile="preview").connect(footage, "image", tracks, "image")
        self.assertTrue(self.editor.commit_graph(graph))
        self.assertFalse(quality.isHidden())
        edit = self.select_inline(tracks)
        entered = Event()
        completed = []

        def work(progress, cancel):
            progress("Testing inline job")
            entered.set()
            cancel.wait(2)
            check_cancel(cancel)

        edit._start("Трекинг 2D-точки", work, completed.append)
        self.wait_for(lambda: entered.is_set() and self.editor.canvas._active_job == tracks)
        self.assertIs(edit.threads, self.window.threads)
        self.assertFalse(edit.plate.allow_import)
        self.assertTrue(self.window.cancel_button.isVisible())
        self.window.cancel_button.click()
        self.wait_for(lambda: self.window.threads is None)
        self.assertFalse(completed)
        self.assertIsNone(self.editor.canvas._active_job)
        self.assertIsNone(edit.threads)
        self.assertTrue(self.editor.inline_visible)
        self.assertTrue(edit.plate.allow_import)


if __name__ == "__main__":
    unittest.main()
