"""The primary UI opens an editable graph and runs only the connected branch."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from qt_test_helpers import close_test_window, discard_workspace

from camtrack.graph_runtime import GraphRunner
from camtrack.graph_types import Camera, Clip, Context, FrameStream, Splats
from camtrack.node_api import ALPHA, IMAGE, SPLATS, NodeSpec, NodeType
from camtrack.node_catalog import CATALOG
from camtrack.node_graph import Graph, Link, Node, default_graph, graph_path, load_graph, save_graph
from camtrack.node_render import MatteValue
from camtrack.project import ShotProject, write_json
from camtrack.workflow_window import WorkflowWindow


class WorkflowWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        root = self.directory / "shot"
        frames = [{"index": i, "time_seconds": i / 24, "file_name": f"{i:06d}.png"} for i in range(4)]
        self.project = ShotProject(root, {"version": 1, "title": "Graph first", "fps": "24", "frames": frames,
                                          "image_size": [96, 54]})
        self.project.frames_dir.mkdir(parents=True)
        for index, color in enumerate(("red", "green", "blue", "orange")):
            image = QImage(96, 54, QImage.Format.Format_RGB32)
            image.fill(QColor(color))
            self.assertTrue(image.save(str(self.project.frame_path(index))))
        self.project.save()
        self.window = WorkflowWindow(settings=QSettings(str(self.directory / "settings.ini"), QSettings.Format.IniFormat))
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.show()
        self.addCleanup(self._close_windows)
        self.errors = []
        self.window._problem = self.errors.append
        self.editor = self.window.node_editor

    def _close_windows(self):
        close_test_window(self.window)

    def wait_for(self, ready):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            self.app.processEvents()
            self.assertFalse(self.errors, self.errors)
            if ready():
                return
            time.sleep(.005)
        self.fail(self.window.status.text())

    def add(self, kind):
        self.editor.canvas.add_node(kind, connect=False)
        ident = self.editor.canvas.selected_id
        self.assertEqual(self.editor.graph.node(ident).kind, kind)
        return ident

    def test_empty_main_workspace_exports_only_connected_range(self):
        self.assertTrue(self.editor.active)
        self.assertTrue(self.window.workspace_navigation.isHidden())
        self.window.open_project(self.project)
        self.assertEqual(self.editor.graph.nodes, ())
        self.assertFalse(graph_path(self.project).exists())
        self.window._change_language("en")
        self.assertIn("Sources", [a.text() for a in self.editor.add.menu().actions() if a.menu()])
        self.window._change_language("ru")
        self.assertIn("Источники", [a.text() for a in self.editor.add.menu().actions() if a.menu()])
        footage = self.add("footage")
        region = self.add("clip_range")
        result = self.add("export_plates")
        self.add("depth")  # Deliberately disconnected from the branch we execute.
        graph = self.editor.graph.connect(footage, "image", region, "image").connect(region, "image", result, "image")
        self.assertTrue(self.editor.commit_graph(graph.edit(region, first=2, last=3)))
        self.editor.canvas.select_node(result)
        self.assertTrue(self.editor.run_node.isEnabled())
        with patch("camtrack.workflow_window.QFileDialog.getExistingDirectory", return_value=str(self.directory)):
            self.editor.run_node.click()
            self.wait_for(lambda: self.window.threads is None)
        self.assertEqual((self.editor._pinned, self.editor._pinned_output), (region, "image"))
        self.assertEqual(self.window.slider.value(), 1)
        folder = self.editor.output_path(result)
        self.assertEqual(sorted(file.name for file in folder.glob("*.png")), ["000001.png", "000002.png"])
        self.assertEqual(QImage(str(folder / "000002.png")).pixelColor(0, 0), QColor("blue"))
        metadata = json.loads((folder / "plates.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["plate_range"], [1, 2])

    def test_settings_vertical_layout_and_reset_parameters_with_undo(self):
        self.window.open_project(self.project)
        footage = self.add("footage")
        clip = self.add("clip_range")
        graph = self.editor.graph.connect(footage, "image", clip, "image")
        graph = graph.edit(clip, first=2, last=3).rename(clip, "Review range").set_compact(clip, True)
        self.assertTrue(self.editor.commit_graph(graph))
        self.editor.canvas.select_node(clip)
        menu = next(action.menu() for action in self.window.settings_menu.actions()
                    if action.menu() and any(item.data() == "vertical" for item in action.menu().actions()))
        next(item for item in menu.actions() if item.data() == "vertical").trigger()
        self.assertTrue(self.editor.canvas.vertical)
        self.assertEqual(self.editor.splitter.orientation(), Qt.Orientation.Horizontal)
        self.assertEqual(self.window.preferences.store.value("graph_layout"), "vertical")
        self.assertTrue(self.editor.restore_parameters.isEnabled())
        self.editor.restore_parameters.click()
        edited = self.editor.graph.node(clip)
        self.assertEqual((edited.params["first"], edited.params["last"]), (1, 0))
        self.assertEqual(edited.name, "Review range")
        self.assertTrue(edited.compact)
        self.assertEqual(self.editor.graph.links, graph.links)
        self.assertFalse(self.editor.restore_parameters.isEnabled())
        self.window.undo_action.trigger()
        self.assertEqual(self.editor.graph, graph)

    def test_node_card_button_and_double_click_keep_preview_and_graph_edits_separate(self):
        def evaluate(context, _node, _inputs):
            clip = Clip(context.project)

            def read(_index, **_options):
                return MatteValue(np.full((54, 96), .5, np.float32))

            return {"alpha": FrameStream("matte", clip, read), "image": clip}

        module = NodeType("test_card_preview", NodeSpec("Passes", outputs=(ALPHA, IMAGE)), evaluate)
        CATALOG.register(module)
        self.addCleanup(CATALOG.unregister, module.kind)
        graph = Graph((Node("media", "footage", 0, 0), Node("result", module.kind, 200, 0)))
        save_graph(self.project, graph, workflow=True)
        self.project.save(workspace={"node_preview": "media", "node_preview_output": "image"})
        self.window.open_project(self.project)
        editor = self.editor
        canvas = editor.canvas
        card = canvas._cards["result"]
        left = Qt.MouseButton.LeftButton
        self.wait_for(lambda: editor.plate.image.pixelColor(0, 0) == QColor("red"))

        QTest.mouseClick(canvas.viewport(), left, pos=canvas.mapFromScene(card.sceneBoundingRect().center()))
        self.assertEqual((canvas.selected_id, editor._pinned), ("result", "media"))
        button = canvas.mapFromScene(card.compact_button.sceneBoundingRect().center())
        QTest.mouseClick(canvas.viewport(), left, pos=button)
        self.assertEqual(editor._pinned, "media")
        self.assertTrue(editor.graph.node("result").compact)
        self.assertTrue(load_graph(self.project, workflow=True).node("result").compact)

        QTest.mouseDClick(canvas.viewport(), left, pos=canvas.mapFromScene(card.sceneBoundingRect().center()))
        self.wait_for(lambda: not editor.plate.matte_layer.isNull())
        self.assertEqual(editor.plate.matte_layer.pixelColor(0, 0).alpha(), 63)
        self.assertEqual((editor._pinned, editor._pinned_output), ("result", "alpha"))
        self.assertTrue(editor.graph.node("result").compact)
        self.window.undo_action.trigger()
        self.assertEqual(editor.graph, graph)
        self.assertEqual((editor._pinned, editor._pinned_output), ("result", "alpha"))
        self.assertFalse(load_graph(self.project, workflow=True).node("result").compact)

        editor.pin("result", "image")
        QTest.mouseDClick(canvas.viewport(), left, pos=canvas.mapFromScene(card.sceneBoundingRect().center()))
        self.wait_for(lambda: editor.plate.matte_layer.isNull())
        self.assertEqual((editor._pinned, editor._pinned_output), ("result", "image"))

    def test_manual_tracks_use_the_selected_node_workspace(self):
        self.window.open_project(self.project)
        footage = self.add("footage")
        first = self.add("tracks")
        second = self.add("tracks")
        graph = self.editor.graph.connect(footage, "image", first, "image").connect(footage, "image", second, "image")
        self.assertTrue(self.editor.commit_graph(graph))
        self.editor.canvas.select_node(first)
        self.wait_for(lambda: self.window.threads is None and self.editor.inline_workbench is not None)
        edit = self.editor.inline_workbench
        self.assertEqual(edit.node_id, first)
        self.assertFalse(edit.isWindow())
        self.assertTrue(self.editor.inline_host.isAncestorOf(edit.point_panel))
        self.assertIs(self.editor.preview_stack.currentWidget(), edit.preview)
        self.wait_for(edit.point_panel.add.isEnabled)
        edit.point_panel.add.click()
        edit.plate.point_placed.emit(52., 26.)
        self.assertEqual(len(edit.user_tracks), 1)
        self.editor.canvas.select_node(second)
        self.wait_for(lambda: self.window.threads is None and self.editor.inline_workbench is not None
                      and self.editor.inline_workbench.node_id == second)
        runner = GraphRunner(Context(self.project, graph))
        track, = runner.evaluate(first).tracks
        self.assertEqual(track.samples[0].x, 52.)
        self.assertEqual(runner.evaluate(second).tracks, ())
        self.assertNotIn("point_tracks", ShotProject.open(self.project.directory).data)

    def test_inline_workspace_save_failure_and_discard(self):
        self.window.open_project(self.project)
        footage, tracks = self.add("footage"), self.add("tracks")
        self.assertTrue(self.editor.commit_graph(self.editor.graph.connect(footage, "image", tracks, "image")))
        self.editor.canvas.select_node(tracks)
        self.wait_for(lambda: self.window.threads is None and self.editor.inline_workbench is not None)
        edit = self.editor.inline_workbench
        with patch.object(edit, "save_workspace", return_value=False) as save:
            with patch.object(self.window, "_confirm_project_save", return_value=QMessageBox.StandardButton.Save):
                self.window.close_project_action.trigger()
            self.assertIs(self.window.project, self.project)
            self.assertIs(self.editor.inline_workbench, edit)
            with discard_workspace(self.window):
                self.window.close_project_action.trigger()
        save.assert_called_once()
        self.assertIsNone(self.window.project)
        self.assertIsNone(self.editor.inline_workbench)
        self.assertTrue(graph_path(self.project, workflow=True).is_file())

    def test_solve_automatically_reviews_its_own_camera_and_uses_existing_result(self):
        graph = Graph((Node("media", "footage", 0, 0), Node("part", "clip_range", 200, 0, {"first": 2}),
                       Node("cam", "solve_camera", 400, 0), Node("other", "solve_camera", 400, 160)), (
            Link("media", "image", "part", "image"), Link("part", "image", "cam", "image"),
            Link("media", "image", "other", "image"),
        ))
        save_graph(self.project, graph, workflow=True)
        self.project.save(workspace={"node_preview": "media", "node_preview_mode": "image"})
        self.window.open_project(self.project)
        editor = self.editor
        self.assertEqual(editor._pinned, "media")
        self.window._seek(1)

        def solve(_images, _work, frames, **_options):
            poses = [dict(f, world_from_camera=None if i == 1 else np.eye(4).tolist(), camera_id=1,
                          observations=[] if i == 1 else [[1, 30., 18., .2]],
                          p95_error_px=(.25, None, 1.8)[i]) for i, f in enumerate(frames)]
            return dict(frames=poses, cameras={"1": dict(model="SIMPLE_PINHOLE", width=96, height=54,
                                                         params=[60., 48., 27.])}, image_size=[96, 54],
                        points=[dict(id=1, xyz=[0., 0., 3.], rgb=[80, 80, 80], track_length=2)],
                        summary=dict(p95_error_px=1.6, registered_frames=2, total_frames=3))

        with patch("camtrack.nodes.solve_camera.find_colmap", return_value=Path("colmap")), \
                patch("camtrack.nodes.solve_camera.solve_shot", side_effect=solve) as backend:
            editor.canvas.select_node("cam")
            self.wait_for(lambda: editor._future is None)
            self.assertEqual(editor._pinned, "media")
            self.assertFalse(editor.pin_button.isHidden())
            editor.pin_button.click()
            self.wait_for(lambda: editor._future is None and bool(editor.preview_note.text()))
            self.assertEqual(editor._pinned, "cam")
            self.assertEqual(backend.call_count, 0)
            editor.pin("media")  # The explicit run must promote its result even from another pinned branch.
            editor.run_node.click()
            self.wait_for(lambda: self.window.threads is None and editor.diagnostics[1] is not None)
            self.assertEqual((editor._pinned, editor._mode), ("cam", "image"))
            self.assertIn("2/3", editor.inspector_note.text())
            self.assertIn("1,60 px", editor.inspector_note.text())
            self.window._change_language("en")
            self.assertIn("1.60 px", editor.inspector_note.text())
            self.window._change_language("ru")
            self.assertEqual(editor.plate.frame["plate_index"], 1)
            self.assertTrue(editor.plate.show_tracks)
            self.assertTrue(editor.gap.isVisible() and editor.peak.isVisible())
            editor.gap.click()
            self.assertEqual(self.window.slider.value(), 2)
            editor.peak.click()
            self.assertEqual(self.window.slider.value(), 3)
            self.assertEqual(editor.error_timeline.frames[3]["p95_error_px"], 1.8)
            editor._choose_shot_layout("split_scene")
            self.wait_for(lambda: editor._preview_3d._solution is not None)
            editor.canvas.select_node("other")
            self.wait_for(lambda: editor._future is None and editor.diagnostics[0] == "other")
            self.assertEqual(editor._pinned, "cam")
            self.assertEqual(editor._mode, "split_scene")
            self.assertIsNotNone(editor._preview_3d._solution)
            self.assertIsNotNone(editor.plate.frame)
            self.assertEqual(editor.error_timeline.frames[3]["p95_error_px"], 1.8)
            self.assertTrue(editor.peak.isHidden())
            editor.pin_button.click()
            self.wait_for(lambda: editor._future is None and editor._preview_3d._solution is None)
            self.assertEqual(editor._pinned, "other")
            self.assertEqual(editor._mode, "split_scene")
            self.assertIsNone(editor.diagnostics[1])
            self.assertIsNone(editor.plate.frame)
            self.assertFalse(any("p95_error_px" in f for f in editor.error_timeline.frames))
            self.assertTrue(editor.peak.isHidden())
            self.assertTrue(editor.preview_note.text())
            editor.canvas.select_node("cam")
            editor.pin_button.click()
            self.wait_for(lambda: editor.diagnostics[1] and editor._preview_3d._solution)
            self.assertEqual(editor.diagnostics[1].tracking_gaps, (2,))
            self.window.save_action.trigger()
            self.window.open_project(ShotProject.open(self.project.directory))
            self.wait_for(lambda: editor.diagnostics[1] is not None and editor._future is None)
            self.assertEqual((editor.canvas.selected_id, editor._mode), ("cam", "split_scene"))
            backend.assert_called_once()

    def test_pinned_preview_keeps_pass_and_scene_sources_while_selecting_other_nodes(self):
        nodes = [Node("media", "footage", 0, 0)]
        links = []
        for index, (prefix, kind) in enumerate((("depth", "depth"), ("matte", "rvm_matte"),
                                                ("camera", "solve_camera"))):
            for number in (1, 2):
                ident = f"{prefix}{number}"
                nodes.append(Node(ident, kind, number * 220, index * 120))
                links.append(Link("media", "image", ident, "image"))
        save_graph(self.project, Graph(tuple(nodes), tuple(links)), workflow=True)
        self.project.save(workspace={"node_preview": "media", "node_preview_output": "image",
                                     "shot_layout": "split_scene", "plate_display": "depth"})
        self.window.open_project(self.project)
        editor = self.editor
        self.wait_for(lambda: editor._desired is not None)
        wanted = editor._desired
        self.assertEqual(wanted.depth_node, "depth2")
        self.assertEqual(wanted.matte_nodes[0][0], "matte2")
        self.assertEqual(wanted.scene_nodes[0][0], "camera2")
        for ident in ("depth1", "matte1", "camera1"):
            editor.canvas.select_node(ident)
            current = editor._desired
            self.assertEqual((current.target, current.target_output, current.mode), ("media", "image", "split_scene"))
            self.assertEqual((current.depth_node, current.depth_output), (wanted.depth_node, wanted.depth_output))
            self.assertEqual(current.matte_nodes, wanted.matte_nodes)
            self.assertEqual(current.scene_nodes, wanted.scene_nodes)

    def test_old_inspect_preserves_secondary_output_in_preview_and_workspace(self):
        def evaluate(context, _node, _inputs):
            clip = Clip(context.project)
            def read(_index, **_options):
                return MatteValue(np.full((54, 96), .5, np.float32))
            return {"image": clip, "alpha": FrameStream("matte", clip, read)}

        module = NodeType("test_preview_ports", NodeSpec("Passes", outputs=(IMAGE, ALPHA)), evaluate)
        CATALOG.register(module)
        self.addCleanup(CATALOG.unregister, module.kind)
        doc = {"version": 3, "nodes": [Node("passes", module.kind, 0, 0).record(),
                                        dict(id="screen", kind="viewer", x=200., y=0.)],
               "links": [Link("passes", "alpha", "screen", "input").record()]}
        old = self.project.subdir("work") / "nodes-v3.json"
        old.parent.mkdir()
        write_json(old, doc)
        self.project.save(workspace={"node_preview": "screen", "node_preview_mode": "alpha"})
        self.window.open_project(self.project)
        editor = self.editor
        self.wait_for(lambda: not editor.plate.image.isNull() and editor._future is None)
        self.assertEqual(editor.plate.image.pixelColor(0, 0), QColor(128, 128, 128))
        self.assertEqual((editor._pinned, editor._pinned_output), ("passes", "alpha"))
        editor.canvas.select_node("passes")
        choices = editor.pin_button.menu().actions()
        self.assertEqual([a.data() for a in choices], ["image", "alpha"])
        choices[0].trigger()
        self.wait_for(lambda: editor.plate.image.pixelColor(0, 0) == QColor("red"))
        self.assertTrue(editor.commit_graph(editor.graph.move({"passes": (24, 0)})))
        self.window.save_action.trigger()
        self.window.open_project(ShotProject.open(self.project.directory))
        self.wait_for(lambda: not editor.plate.image.isNull() and editor._future is None)
        self.assertEqual((editor._pinned, editor._pinned_output, editor._mode), ("passes", "image", "image"))
        self.assertEqual(json.loads(old.read_text(encoding="utf-8")), doc)

    def test_sky_mask_port_requires_an_explicit_viewport_selection(self):
        frames = [dict(row, camera_id=1, world_from_camera=np.eye(4).tolist()) for row in self.project.tracking_frames()]
        self.project.save_solution({"frames": frames,
                                    "cameras": {"1": {"model": "SIMPLE_PINHOLE", "width": 96, "height": 54,
                                                      "params": [72., 48., 27.]}},
                                    "summary": {"profile": "full", "registered_frames": len(frames),
                                                "total_frames": len(frames)},
                                    "points": [], "solve_token": "sky-camera"})
        graph = (Graph((Node("media", "footage", 0, 0), Node("camera", "project_camera", 245, 0),
                        Node("scene", "build_splats", 490, 0)))
                 .connect("media", "image", "camera", "image").connect("camera", "camera", "scene", "camera"))

        def train(_solution, _images, directory, **settings):
            self.assertNotIn("exclude_sky", settings)
            directory.mkdir(parents=True)
            path = directory / "scene.ply"
            path.write_bytes(b"PLY fixture")
            return {"ply": path, "backend": "gsplat"}

        with patch("camtrack.splats.build_splats", side_effect=train):
            self.assertIsInstance(GraphRunner(Context(self.project, graph, execute=True)).evaluate("scene"), Splats)
        save_graph(self.project, graph, workflow=True)
        self.window._change_language("en")
        self.window.open_project(self.project)
        editor = self.editor
        editor.canvas.select_node("scene")
        control = editor.properties.controls["exclude_sky"][2]
        self.assertEqual(control.text(), "Exclude sky")
        self.assertFalse(control.isChecked())
        self.assertEqual(editor.result_preview("scene"), ("scene", "splats"))
        self.assertIsNone(editor.canvas._cards["scene"].thumbnail_output)
        self.assertNotIn(("scene", "sky"), editor._desired.matte_nodes)
        self.assertEqual((editor._pinned, editor._pinned_output), ("media", "image"))

        choices = editor.pin_button.menu().actions()
        self.assertEqual([action.data() for action in choices], ["splats", "sky"])
        self.assertEqual(choices[1].text(), "Sky mask")
        choices[1].trigger()
        self.wait_for(lambda: editor.preview_note.text() == "Sky exclusion is disabled in the node settings.")
        self.assertEqual((editor._pinned, editor._pinned_output), ("scene", "sky"))
        self.assertEqual(editor._desired.matte_nodes[0], ("scene", "sky"))
        self.assertEqual(editor.plate.image.pixelColor(0, 0), QColor("red"))

        control.click()
        self.assertTrue(editor.graph.node("scene").params["exclude_sky"])
        self.assertEqual((editor._pinned, editor._pinned_output), ("scene", "sky"))
        self.window.undo_action.trigger()
        self.assertFalse(editor.graph.node("scene").params["exclude_sky"])

    def test_execution_outlines_the_running_dependency_and_displays_computed_ports(self):
        dependency_ready, result_ready = Event(), Event()

        def dependency(context, _node, inputs):
            if context.execute and not dependency_ready.wait(5):
                raise TimeoutError("The test did not release the dependency.")
            return inputs["image"]

        def passes(context, _node, inputs):
            if context.execute and not result_ready.wait(5):
                raise TimeoutError("The test did not release the result.")
            clip = inputs["image"]
            fill = .5 if context.execute else 0.

            def read(_index, **_options):
                return MatteValue(np.full((54, 96), fill, np.float32))

            return {"image": clip, "alpha": FrameStream("matte", clip, read)}

        module_a = NodeType("test_compute_dependency", NodeSpec("Dependency", inputs=(IMAGE,), outputs=(IMAGE,)), dependency)
        module_b = NodeType("test_compute_passes", NodeSpec("Passes", inputs=(IMAGE,), outputs=(ALPHA, IMAGE)), passes)
        for module in (module_a, module_b):
            CATALOG.register(module)
            self.addCleanup(CATALOG.unregister, module.kind)
        self.addCleanup(dependency_ready.set)
        self.addCleanup(result_ready.set)
        graph = Graph((Node("media", "footage", 0, 0), Node("dep", module_a.kind, 200, 0),
                       Node("result", module_b.kind, 400, 0)), (
            Link("media", "image", "dep", "image"), Link("dep", "image", "result", "image"),
        ))
        save_graph(self.project, graph, workflow=True)
        self.project.save(workspace={"node_preview": "media", "node_preview_mode": "image"})
        self.window.open_project(self.project)
        editor = self.editor
        editor.canvas.select_node("result")
        editor.run_node.click()
        self.wait_for(lambda: editor.canvas._active_job == "dep")
        self.assertEqual(editor.canvas.selected_id, "result")
        self.assertEqual(editor._pinned, "media")
        dependency_ready.set()
        self.wait_for(lambda: editor.canvas._active_job == "result")
        result_ready.set()
        self.wait_for(lambda: self.window.threads is None and not editor.plate.matte_layer.isNull())
        self.assertIsNone(editor.canvas._active_job)
        self.assertEqual((editor._pinned, editor._pinned_output), ("result", "alpha"))
        self.assertEqual(editor.plate.matte_layer.pixelColor(0, 0).alpha(), 63)
        editor.pin("result", "image")
        self.wait_for(lambda: editor.plate.matte_layer.isNull())
        self.assertEqual(editor.plate.image.pixelColor(0, 0), QColor("red"))
        editor.run_node.click()
        self.wait_for(lambda: self.window.threads is None)
        self.assertEqual((editor._pinned, editor._pinned_output), ("result", "image"))

    def test_completed_splats_override_the_saved_display_in_split_view(self):
        path = self.directory / "completed.ply"

        def evaluate(context, _node, _inputs):
            if not context.execute:
                raise RuntimeError("This result lives only in the executed graph.")
            clip = Clip(context.project)
            solution = {"frames": [], "cameras": {}, "points": []}
            return Splats(path, clip, camera=Camera(clip, solution))

        module = NodeType("test_compute_splats", NodeSpec("Splats", outputs=(SPLATS,)), evaluate)
        CATALOG.register(module)
        self.addCleanup(CATALOG.unregister, module.kind)
        graph = Graph((Node("media", "footage", 0, 0), Node("result", module.kind, 200, 0),
                       Node("missing", module.kind, 400, 0)))
        save_graph(self.project, graph, workflow=True)
        self.project.save(workspace={"node_preview": "media", "shot_layout": "split_scene",
                                     "viewport_scene_display": "points"})
        with patch("camtrack.viewport.SceneViewport._render", new=lambda view: None):
            self.window.open_project(self.project)
            editor = self.editor
            editor.canvas.select_node("result")
            editor.run_node.click()
            self.wait_for(lambda: self.window.threads is None and isinstance(editor._scene_key, Splats))
            self.assertEqual((editor._pinned, editor._mode), ("result", "split_scene"))
            self.assertTrue(editor._preview_3d._available_modes()["points"])
            self.assertEqual(editor._preview_3d.mode_combo.currentData(), "splats")
            self.assertEqual(editor.workspace_values()["viewport_scene_display"], "points")
            canvas = editor.canvas
            missing = canvas.mapFromScene(canvas._cards["missing"].sceneBoundingRect().center())
            QTest.mouseDClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=missing)
            self.wait_for(lambda: editor._scene_key is None and bool(editor.preview_note.text()))
            self.assertEqual((editor._pinned, editor._pinned_output), ("missing", "splats"))

    def test_v1_graph_keeps_connections_and_is_preserved_on_save(self):
        original = default_graph().as_dict()
        original["version"] = 1
        path = graph_path(self.project)
        path.parent.mkdir()
        write_json(path, original)
        before = path.read_bytes()
        self.window.open_project(self.project)
        self.assertEqual(len(self.editor.graph.links), len(original["links"]))
        self.assertEqual(self.editor.graph.node("matte").params["source"], "project")
        self.assertTrue(self.editor.graph.node("footage").params["legacy_optics"])
        newer = self.editor.graph.edit("z_range", far=42.)
        self.assertTrue(self.editor.commit_graph(newer))
        self.assertEqual(path.read_bytes(), before)
        self.assertTrue(graph_path(self.project, workflow=True).is_file())
        self.window.open_project(ShotProject.open(self.project.directory))
        self.assertEqual(self.editor.graph, newer)


if __name__ == "__main__":
    unittest.main()
