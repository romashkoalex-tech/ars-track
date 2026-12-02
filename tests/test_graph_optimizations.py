"""Shared frame sampling, incremental preview evaluation, and native graph naming."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from qt_test_helpers import close_test_window

from camtrack.graph_runtime import GraphRunner
from camtrack.graph_types import Camera, Clip, Context, FrameStream
from camtrack.node_api import ALPHA, NodeSpec, NodeType, number
from camtrack.node_catalog import CATALOG
from camtrack.node_graph import Graph, Link, Node, load_graph, save_graph
from camtrack.node_render import MatteValue
from camtrack.project import ShotProject
from camtrack.workflow_editor import PreviewSource
from camtrack.workflow_window import WorkflowWindow


class GraphOptimizationsTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        frames = [dict(index=i, file_name=f"{i:06d}.png", time_seconds=i / 24) for i in range(4)]
        self.shot = ShotProject(Path(directory.name), dict(title="Branches", fps="24", image_size=[8, 2], frames=frames))
        self.clip = Clip(self.shot)
        self.reads = Counter()
        self.builds = Counter()

        def source(context, node, _inputs):
            self.builds[node.id] += 1
            def read(index, *, max_side, cancel):
                self.reads[node.id, index, max_side] += 1
                return MatteValue(np.full((2, max_side or 8), node.params["level"], dtype=np.float32))
            return FrameStream("matte", Clip(context.project), read)

        spec = NodeSpec("Test alpha", outputs=(ALPHA,), parameters=(number("level", .8, 0., 1.),))
        self.register(NodeType("fixture_shared_alpha", spec, source))

    def register(self, module):
        CATALOG.register(module)
        self.addCleanup(CATALOG.unregister, module.kind)

    def branches(self):
        return Graph((Node("a", "fixture_shared_alpha", 0, 0), Node("b", "fixture_shared_alpha", 0, 100),
                      Node("inverse", "invert_matte", 200, 0), Node("product", "combine_mattes", 400, 0),
                      Node("result", "combine_mattes", 600, 0, {"operation": "union"}),
                      Node("independent", "invert_matte", 200, 100)), (
            Link("a", "alpha", "inverse", "alpha"), Link("inverse", "alpha", "product", "a"),
            Link("a", "alpha", "product", "b"), Link("product", "alpha", "result", "a"),
            Link("a", "alpha", "result", "b"), Link("b", "alpha", "independent", "alpha"),
        ))

    def test_repeated_matte_input_is_sampled_once_per_output_frame_and_resolution(self):
        output = GraphRunner(Context(self.shot, self.branches())).evaluate("result")
        for index, size in ((1, 8), (2, 8), (1, 4), (1, 8)):
            pixels = output.sample(index, max_side=size).pixels
            self.assertEqual(pixels.shape, (2, size))
            np.testing.assert_allclose(pixels, .8)
        self.assertEqual(self.reads, {("a", 1, 8): 2, ("a", 2, 8): 1, ("a", 1, 4): 1})
        self.assertEqual(self.builds, {"a": 1})

    def test_resampled_sizes_in_one_request_and_release_on_error_and_cancel(self):
        alpha = GraphRunner(Context(self.shot, self.branches())).evaluate("a")
        cancel = Event()
        mode = "error"

        def read(index, *, max_side, cancel):
            a = alpha.sample(index, max_side=max_side, cancel=cancel)
            b = alpha.sample(index, max_side=2, cancel=cancel)
            if mode == "error":
                raise ValueError("bad frame")
            if mode == "cancel":
                cancel.set()
            again = alpha.sample(index, max_side=max_side, cancel=cancel)
            self.assertEqual(b.pixels.shape, (2, 2))
            np.testing.assert_array_equal(a.pixels, again.pixels)
            return again

        reader = FrameStream("matte", self.clip, read, sources=(alpha, alpha))
        with self.assertRaisesRegex(ValueError, "bad frame"):
            reader.sample(1, max_side=4, cancel=cancel)
        mode = "cancel"
        with self.assertRaises(InterruptedError):
            reader.sample(1, max_side=4, cancel=cancel)
        cancel.clear()
        mode = "ready"
        self.assertEqual(reader.sample(1, max_side=4, cancel=cancel).pixels.shape, (2, 4))
        self.assertEqual(self.reads, {("a", 1, 4): 3, ("a", 1, 2): 3})

    def test_legacy_plugin_can_edit_pixels_without_contaminating_a_sibling_branch(self):
        def modify(_context, _node, inputs):
            alpha = inputs["alpha"]
            def read(index, **args):
                value = alpha.sample(index, **args)
                value.pixels.fill(1.)
                return value
            # This module uses the original API and omits a source list.
            return FrameStream("matte", alpha.clip, read)

        self.register(NodeType("fixture_edit_pixels", NodeSpec("Paint", inputs=(ALPHA,), outputs=(ALPHA,)), modify))
        graph = Graph((Node("a", "fixture_shared_alpha", 0, 0), Node("paint", "fixture_edit_pixels", 200, 0),
                       Node("output", "combine_mattes", 400, 0)), (
            Link("a", "alpha", "paint", "alpha"), Link("paint", "alpha", "output", "a"),
            Link("a", "alpha", "output", "b"),
        ))
        output = GraphRunner(Context(self.shot, graph)).evaluate("output")
        np.testing.assert_allclose(output.sample(0).pixels, .8)
        self.assertEqual(self.reads, {("a", 0, None): 1})

    def test_plugin_reusing_decode_buffer_keeps_cached_frames_independent(self):
        buffer = np.empty((2, 2), dtype=np.float32)
        def decode(index, **_args):
            buffer.fill(index / 10.)
            return MatteValue(buffer)
        alpha = FrameStream("matte", self.clip, decode)

        def temporal(index, **args):
            values = [alpha.sample(frame, **args).pixels[0, 0] for frame in (index, index + 1, index)]
            return MatteValue(np.array([values]))

        effect = FrameStream("matte", self.clip, temporal, sources=(alpha, alpha))
        np.testing.assert_allclose(effect.sample(2).pixels, [[.2, .3, .2]])

    def test_preview_retains_unaffected_values_and_invalidates_changed_consumers(self):
        graph = self.branches()
        runner = GraphRunner(Context(self.shot, graph))
        result, stable = runner.evaluate("result"), runner.evaluate("independent")
        layout = graph.move({"inverse": (260, 75)}).rename("result", "Combined").set_compact("inverse", True)
        self.assertEqual(runner.update_preview_graph(layout), set())
        self.assertIs(runner.evaluate("result"), result)
        changed = layout.edit("a", level=.4)
        self.assertEqual(runner.update_preview_graph(changed), {"a", "inverse", "product", "result"})
        np.testing.assert_allclose(runner.evaluate("result").sample(0).pixels, .4)
        self.assertIs(runner.evaluate("independent"), stable)
        rewired = changed.connect("b", "alpha", "inverse", "alpha")
        self.assertEqual(runner.update_preview_graph(rewired), {"inverse", "product", "result"})
        np.testing.assert_allclose(runner.evaluate("product").sample(0).pixels, .08)
        self.assertIs(runner.evaluate("independent"), stable)
        removed = rewired.remove(("a",))
        self.assertEqual(runner.update_preview_graph(removed), {"a", "product", "result"})
        with self.assertRaises(ValueError):
            runner.evaluate("result")
        self.assertIs(runner.evaluate("independent"), stable)
        self.assertEqual(self.builds, {"a": 2, "b": 1})

    def test_completed_camera_survives_layout_and_unrelated_edits(self):
        graph = Graph((Node("media", "footage", 0, 0), Node("camera", "solve_camera", 200, 0)),
                      (Link("media", "image", "camera", "image"),))
        camera = Camera(self.clip, {"frames": []})
        with ThreadPoolExecutor(max_workers=1) as pool:
            preview = PreviewSource(self.shot, pool, None, completed=(graph, "camera", camera))
            layout = graph.rename("camera", "Kept")
            runner = preview.runner(layout)
            self.assertEqual(preview.review_camera(runner, "camera", "camera"), (camera, ""))
            self.assertIs(preview.scene(runner, (("camera", "camera"),)), camera)
            unrelated = layout.add("invert_matte", 0, 100)
            self.assertIs(preview.runner(unrelated), runner)
            self.assertIs(preview.review_camera(runner, "camera", "camera")[0], camera)
            disconnected = unrelated.disconnect("camera", "image")
            self.assertIs(preview.runner(disconnected), runner)
            value, error = preview.review_camera(runner, "camera", "camera")
            self.assertIsNone(value)
            self.assertTrue(error)
            self.assertIsNone(preview.scene(runner, (("camera", "camera"),)))


class NodeNameUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_f2_commits_escape_cancels_and_history_preserves_the_pinned_port(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frames = [dict(index=i, file_name=f"{i:06d}.png", time_seconds=i / 24) for i in range(3)]
            project = ShotProject(root / "shot", dict(version=1, title="Named branches", fps="24",
                                                      image_size=[48, 24], frames=frames))
            project.frames_dir.mkdir(parents=True)
            for i in range(len(frames)):
                image = QImage(48, 24, QImage.Format.Format_RGB32)
                image.fill(QColor(40 + i, 72, 11))
                self.assertTrue(image.save(str(project.frame_path(i))))
            graph = Graph((Node("media", "footage", 0, 0), Node("clip", "clip_range", 200, 0),
                           Node("other", "clip_range", 200, 100)), (Link("media", "image", "clip", "image"),
                                                                    Link("media", "image", "other", "image")))
            save_graph(project, graph, workflow=True)
            project.save(workspace={"node_preview": "clip", "node_preview_output": "image", "node_preview_mode": "image"})
            with patch("camtrack.node_module_menu.modules_directory", return_value=root / "modules"):
                window = WorkflowWindow(settings=QSettings(str(root / "ui.ini"), QSettings.Format.IniFormat))
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            try:
                window.show()
                window.activateWindow()
                window.open_project(project)
                editor = window.node_editor
                editor.canvas.select_node("clip")
                editor.canvas.setFocus()
                until = monotonic() + 4
                while (editor.plate.image.isNull() or not window.isActiveWindow()) and monotonic() < until:
                    self.app.processEvents()
                    sleep(.005)
                self.assertFalse(editor.plate.image.isNull())
                QTest.keyClick(editor.canvas, Qt.Key.Key_F2)
                self.assertTrue(editor.node_name.hasFocus())
                QTest.keyClicks(editor.node_name, "Street wide")
                QTest.keyClick(editor.node_name, Qt.Key.Key_Return)
                self.assertEqual(editor.graph.node("clip").name, "Street wide")
                self.assertIn("Street wide", editor.preview_label.text())
                self.assertEqual(load_graph(project, workflow=True).node("clip").name, "Street wide")
                QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
                self.assertEqual(editor.graph.node("clip").name, "")
                QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
                self.assertEqual(editor.graph.node("clip").name, "Street wide")
                QTest.keyClick(editor.canvas, Qt.Key.Key_F2)
                QTest.keyClicks(editor.node_name, "Discard")
                QTest.keyClick(editor.node_name, Qt.Key.Key_Escape)
                self.assertEqual(editor.graph.node("clip").name, "Street wide")
                editor.canvas.select_node("other")
                self.assertEqual(editor._pinned, "clip")
                window.undo_action.trigger()
                self.assertEqual(editor.graph.node("clip").name, "")
                self.assertNotIn("Street wide", editor.preview_label.text())
                window.redo_action.trigger()
                self.assertIn("Street wide", editor.preview_label.text())
                editor.canvas.select_node("clip")
                card = editor.canvas._cards["clip"]
                point = editor.canvas.mapFromScene(card.compact_button.sceneBoundingRect().center())
                QTest.mouseClick(editor.canvas.viewport(), Qt.MouseButton.LeftButton, pos=point)
                self.assertTrue(editor.graph.node("clip").compact)
                self.assertTrue(load_graph(project, workflow=True).node("clip").compact)
                window.undo_action.trigger()
                self.assertFalse(editor.graph.node("clip").compact)
                window.redo_action.trigger()
                self.assertTrue(editor.graph.node("clip").compact)
                window.save_action.trigger()
                window.open_project(ShotProject.open(project.directory))
                self.assertEqual((editor._pinned, editor._pinned_output), ("clip", "image"))
                self.assertEqual(editor.graph.node("clip").name, "Street wide")
                self.assertTrue(editor.graph.node("clip").compact)
            finally:
                close_test_window(window)
                window.deleteLater()
                self.app.processEvents()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
