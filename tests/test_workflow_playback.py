"""Exercise the graph transport and the shared shot view with native Qt widgets."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QSpinBox

from camtrack.graph_types import Clip, FrameStream, Mesh, Splats
from camtrack.node_api import ALPHA, CAMERA, DEPTH, MESH, NodeSpec, NodeType
from camtrack.node_catalog import CATALOG
from camtrack.node_graph import Graph, Link, Node, save_graph
from camtrack.node_render import DepthStatus, DepthValue, MatteValue
from camtrack.project import ShotProject
from camtrack.viewport_scene import ViewProjection
from camtrack.workflow_window import WorkflowWindow


class WorkflowPlaybackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        frames = [dict(index=i, time_seconds=i / 24., file_name=f"{i:06d}.png") for i in range(12)]
        self.project = ShotProject(root / "shot", dict(version=1, title="Playback", fps="24", frames=frames,
                                                      image_size=[192, 108]))
        self.project.frames_dir.mkdir(parents=True)
        for index in range(len(frames)):
            image = QImage(192, 108, QImage.Format.Format_RGB32)
            image.fill(QColor(index * 20, 50, 80))
            self.assertTrue(image.save(str(self.project.frame_path(index))))
        self.project.save()
        poses = [dict(frame, world_from_camera=np.eye(4).tolist(), camera_id=1, p95_error_px=1.2,
                      observations=[[1, 96, 54, .2]]) for frame in self.project.tracking_frames()]
        self.project.save_solution(dict(solve_token="playback-camera", image_size=[192, 108], frames=poses,
                                        cameras={"1": dict(model="SIMPLE_PINHOLE", width=192, height=108,
                                                           params=[124., 96., 54.])},
                                        points=[dict(id=1, xyz=[0., 0., 3.], rgb=[200, 200, 200], track_length=12)],
                                        summary=dict(registered_frames=12, total_frames=12)))
        graph = Graph((Node("footage", "footage", 0., 0.), Node("camera", "project_camera", 230., 0.)),
                      (Link("footage", "image", "camera", "image"),))
        save_graph(self.project, graph, workflow=True)
        with patch("camtrack.node_module_menu.modules_directory", return_value=root / "modules"):
            self.window = WorkflowWindow(settings=QSettings(str(root / "settings.ini"), QSettings.Format.IniFormat))
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.resize(1200, 800)
        self.errors = []
        self.window._problem = self.errors.append
        self.window.show()
        self.addCleanup(self._close)
        self.window.open_project(self.project)
        self.editor = self.window.node_editor
        self.editor.pin("footage")
        self.wait_for(lambda: not self.editor.plate.image.isNull())

    def _close(self):
        with patch.object(self.window, "_confirm_project_save", return_value=QMessageBox.StandardButton.Discard):
            self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def wait_for(self, predicate):
        deadline = monotonic() + 8
        while monotonic() < deadline:
            self.app.processEvents()
            self.assertFalse(self.errors, self.errors)
            if predicate():
                return
            sleep(.004)
        self.fail((self.window.status.text(), self.editor.preview_note.text()))

    def choose_layout(self, mode, viewport=None):
        menu = (viewport or self.editor.plate).layout_menu
        next(action for action in menu.actions() if action.data() == mode).trigger()

    def test_node_thumbnail_follows_the_paused_frame_and_expanded_card(self):
        canvas = self.editor.canvas
        self.wait_for(lambda: "footage" in canvas._thumbnails)
        start = canvas._thumbnails["footage"].cacheKey()
        self.assertEqual(canvas._thumbnails["footage"].pixelColor(0, 0), QColor(0, 50, 80))

        self.editor.set_frame(5, playing=True)
        QTest.qWait(90)
        self.assertEqual(canvas._thumbnails["footage"].cacheKey(), start)
        self.window._seek(5)
        self.wait_for(lambda: "footage" in canvas._thumbnails
                      and canvas._thumbnails["footage"].pixelColor(0, 0) == QColor(100, 50, 80))
        self.window._seek(0)
        self.wait_for(lambda: "footage" in canvas._thumbnails and canvas._thumbnails["footage"].cacheKey() == start)

        graph = self.editor.graph
        self.assertTrue(self.editor.commit_graph(graph.set_compact("footage", True)))
        self.wait_for(lambda: "footage" not in canvas._thumbnails)
        self.assertTrue(self.editor.commit_graph(graph))
        self.wait_for(lambda: "footage" in canvas._thumbnails and canvas._thumbnails["footage"].cacheKey() == start)

        self.editor.invalidate_results()
        self.assertNotIn("footage", canvas._thumbnails)
        self.window._refresh_nodes(self.editor._depth_runtime)
        self.wait_for(lambda: "footage" in canvas._thumbnails and canvas._thumbnails["footage"].cacheKey() != start)
        self.assertEqual(canvas._thumbnails["footage"].pixelColor(0, 0), QColor(0, 50, 80))

    def test_stop_keeps_visible_thumbnails_and_samples_the_trim_boundary(self):
        editor, window = self.editor, self.window
        window._seek(5)
        graph = editor.graph
        trim = Node("trim", "clip_range", 480., 0., {"first": 4, "last": 8})
        link = Link("footage", "image", trim.id, "image")
        self.assertTrue(editor.commit_graph(Graph((*graph.nodes, trim), (*graph.links, link))))
        editor.canvas.fit_graph()

        def has_frame(node, index):
            image = editor.canvas._thumbnails.get(node)
            return image is not None and image.pixelColor(0, 0) == QColor(index * 20, 50, 80)

        self.wait_for(lambda: has_frame("footage", 5) and has_frame(trim.id, 5))
        window.loop_button.setChecked(True)
        window.play.click()
        self.wait_for(lambda: window.slider.value() != 5)
        started, release = Event(), Event()
        worker = editor._thumbnails._worker
        render = worker.render

        def slow_render(scope, project, graph, index, targets, cancel):
            if index == 0:
                started.set()
                release.wait(5)
            return render(scope, project, graph, index, targets, cancel)

        with patch.object(worker, "render", slow_render):
            try:
                window.stop_button.click()
                self.assertEqual(window.slider.value(), 0)
                self.assertTrue(has_frame("footage", 5) and has_frame(trim.id, 5))
                self.wait_for(started.is_set)
                self.assertTrue(has_frame(trim.id, 5))
            finally:
                release.set()
        self.wait_for(lambda: has_frame("footage", 0) and has_frame(trim.id, 3))
        window._seek(11)
        self.wait_for(lambda: has_frame("footage", 11) and has_frame(trim.id, 7))

    def test_timeline_and_slider_share_one_frame_axis_while_dragging(self):
        slider, ruler = self.window.slider, self.editor.error_timeline
        self.assertTrue(ruler.isVisible())
        self.assertEqual(ruler.width(), slider.width())
        left, right = slider.track_span()

        def point(widget, index):
            return QPoint(round(left + (right - left) * index / 11), widget.height() // 2)

        self.window._start_play(1)
        QTest.mousePress(ruler, Qt.MouseButton.LeftButton, pos=point(ruler, 7))
        self.assertEqual(self.window.play_direction, 0)
        self.assertTrue(slider.isSliderDown())
        self.assertEqual((slider.value(), ruler.selected), (7, 7))
        QTest.mouseMove(ruler, point(ruler, 3))
        self.assertEqual((slider.value(), ruler.selected), (3, 3))
        QTest.mouseRelease(ruler, Qt.MouseButton.LeftButton, pos=point(ruler, 9))
        self.assertFalse(slider.isSliderDown())
        self.assertEqual((slider.value(), ruler.selected), (9, 9))
        self.wait_for(lambda: self.window._displayed_index == 9)
        self.assertEqual(self.editor.plate.image.pixelColor(0, 0), QColor(180, 50, 80))

        QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=point(slider, 2))
        self.assertEqual((slider.value(), ruler.selected), (2, 2))
        QTest.mouseMove(slider, point(slider, 8))
        QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=point(slider, 11))
        self.wait_for(lambda: self.window._displayed_index == 11)
        self.assertEqual((slider.value(), ruler.selected), (11, 11))

    def test_transport_centers_on_the_preview_with_both_graph_orientations(self):
        editor, panel = self.editor, self.window.playback_panel
        transport, caption = panel.controls, panel.caption
        for vertical, width in ((False, 1220), (True, 930)):
            self.window.resize(width, 760)
            editor.set_vertical_graph(vertical)
            self.app.processEvents()
            center = editor.preview_stack.mapToGlobal(editor.preview_stack.rect().center()).x()
            group_center = transport.mapToGlobal(transport.rect().center()).x()
            self.assertAlmostEqual(center, group_center, delta=1)
            self.assertTrue(panel.rect().contains(caption.geometry()))
            self.assertTrue(caption.rect().contains(self.window.playback_range_button.geometry()))
            if vertical:
                self.assertGreater(caption.geometry().top(), transport.geometry().bottom())
            else:
                self.assertGreater(caption.geometry().left(), transport.geometry().right())

    def test_shot_selector_mounts_both_panes_and_reuses_the_scene(self):
        bar = self.editor.viewer_layout.itemAt(0).layout()
        self.assertEqual(bar.count(), 2)
        self.assertTrue(all(isinstance(bar.itemAt(i).widget(), QLabel) for i in range(bar.count())))
        self.assertEqual([a.data() for a in self.editor.plate.display_menu.actions() if a.isCheckable()],
                         ["image", "matte", "alpha", "depth"])
        self.assertIs(self.editor.plate.layout_button.menu(), self.editor.plate.layout_menu)
        self.assertNotIn(self.editor.plate.layout_menu.menuAction(), self.editor.plate.display_menu.actions())
        self.choose_layout("split_scene")
        view = self.editor._preview_3d
        self.wait_for(lambda: view.isVisible() and not view.canvas.image.isNull())
        self.assertTrue(self.editor.plate.isVisible())
        splitter = self.editor._preview_pair
        self.assertTrue(splitter.widget(0).isAncestorOf(self.editor.plate))
        self.assertIs(splitter.widget(1), view)
        self.assertIs(self.editor.preview_stack.currentWidget(), splitter)
        self.assertTrue(all(size > 0 for size in splitter.sizes()))
        plate = self.editor.plate
        self.wait_for(lambda: plate.mapTo(splitter, QPoint()).y() == view.canvas.mapTo(splitter, QPoint()).y()
                      and plate.height() == view.canvas.height())
        handle = splitter.handle(1)
        self.assertTrue(handle.isVisible())
        self.assertGreaterEqual(handle.width(), 12)
        center = handle.rect().center()
        original_width = splitter.sizes()[0]
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=center)
        QTest.mouseMove(handle, center + QPoint(48, 0))
        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=center)
        dragged_width = splitter.sizes()[0]
        self.assertGreater(dragged_width, original_width)
        view.follow_button.setChecked(True)
        self.window._seek(8)
        self.wait_for(lambda: view.displayed_shot_index() == 8 and self.window._displayed_index == 8)
        self.choose_layout("scene")
        self.assertFalse(self.editor.plate.isVisible())
        self.assertTrue(view.isVisible())
        self.assertIs(view.canvas.layout_button.menu(), view.layout_menu)
        self.assertIs(view.canvas.view_options_button.menu(), view.view_options)
        self.assertNotIn(view.layout_menu.menuAction(), view.display_menu.actions())
        self.assertNotIn(view.view_options.menuAction(), view.display_menu.actions())
        self.choose_layout("image", view)
        self.assertTrue(self.editor.plate.isVisible())
        self.assertFalse(view.isVisible())
        self.choose_layout("split_scene")
        self.assertIs(self.editor._preview_3d, view)
        self.assertTrue(self.editor.plate.isVisible() and view.isVisible())
        self.assertAlmostEqual(splitter.sizes()[0], dragged_width, delta=2)

    def test_camera_follow_waits_for_mesh_and_commits_the_split_pair_together(self):
        editor, window = self.editor, self.window

        def evaluate(ctx, _node, inputs):
            camera = inputs["camera"]
            frames = list(camera.solution["frames"])
            frames[6] = dict(frames[6], world_from_camera=None)
            camera = replace(camera, solution={**camera.solution, "frames": frames})
            splats = Splats(ctx.project.directory / "scene.ply", camera.clip, camera=camera)
            return Mesh(ctx.project.directory / "mesh.ply", camera, splats,
                        {"fusion": {"vertices": 3, "triangles": 1}})

        module = NodeType("test_delayed_mesh", NodeSpec("Delayed mesh", inputs=(CAMERA,), outputs=(MESH,)), evaluate)
        CATALOG.register(module)
        self.addCleanup(CATALOG.unregister, module.kind)
        graph = replace(editor.graph, nodes=(*editor.graph.nodes, Node("mesh", module.kind, 460., 0.)))
        self.assertTrue(editor.commit_graph(graph.connect("camera", "camera", "mesh", "camera")))

        with patch("camtrack.viewport.SceneViewport._render", new=lambda _view: None):
            self.choose_layout("split_scene")
            editor.pin("mesh", "mesh")
            view = editor._preview_3d
            self.wait_for(lambda: isinstance(editor._scene_key, Mesh) and not editor.plate.image.isNull())
            view.follow_button.setChecked(True)

            def show_mesh(index):
                view.canvas.projection = ViewProjection(np.eye(3), np.eye(4), .01, 10., (1, 1), shot_index=index)
                view.shot_presented.emit(index)

            def wait_for_mesh(index):
                self.wait_for(lambda: editor._pending_scene_frame is not None
                              and editor._pending_scene_frame[0].index == index)

            show_mesh(0)
            window._seek(2)
            wait_for_mesh(2)
            self.assertEqual(editor.plate.frame["plate_index"], 0)
            view.shot_presented.emit(1)
            self.assertEqual(editor.plate.frame["plate_index"], 0)
            self.assertTrue(editor.waiting_for_scene_frame())

            window.play_direction, window._play_rate = 1, 24.
            window.play_first, window.play_start = 2, monotonic() - .05
            window._play_tick()
            self.assertEqual(window.slider.value(), 2)
            show_mesh(2)
            self.assertFalse(editor.waiting_for_scene_frame())
            self.assertEqual(editor.plate.frame["plate_index"], view.displayed_shot_index())
            window._play_tick()
            self.assertGreater(window.slider.value(), 2)
            window._pause_play()

            window._seek(6)
            self.wait_for(lambda: (editor.plate.frame or {}).get("plate_index") == 6)
            self.assertFalse(editor.waiting_for_scene_frame())
            window._seek(8)
            wait_for_mesh(8)
            view._gpu_error = "Fixture render error"
            view.shot_presented.emit(-1)
            self.assertFalse(editor.waiting_for_scene_frame())
            self.assertEqual(editor.plate.frame["plate_index"], 8)

            view._gpu_error = ""
            window._seek(9)
            wait_for_mesh(9)
            view.follow_button.setChecked(False)
            self.assertEqual(editor.plate.frame["plate_index"], 9)
            self.assertFalse(editor.waiting_for_scene_frame())

    def test_playback_bounds_control_forward_reverse_loop_and_stop(self):
        window = self.window
        set_start, set_end = window.playback_range_button.menu().actions()[1:3]
        window._seek(3)
        set_start.trigger()
        window._seek(6)
        set_end.trigger()
        self.assertEqual(window._playback_bounds(), (3, 6))
        self.assertEqual(self.editor.error_timeline.playback_range, (3, 6))
        self.assertEqual(self.project.tracking_range, (0, 11))
        window.loop_button.setChecked(False)
        window._seek(0)
        window.play.click()
        self.assertEqual(window.slider.value(), 3)
        self.wait_for(lambda: window.play_direction == 0)
        self.assertEqual(window.slider.value(), 6)
        window._seek(11)
        window.reverse_play.click()
        self.assertEqual(window.slider.value(), 6)
        self.wait_for(lambda: window.play_direction == 0)
        self.assertEqual(window.slider.value(), 3)
        window.loop_button.setChecked(True)
        window._seek(0)
        window.play.click()
        window.timer.stop()
        window._preview_warm_until = 0.
        with patch("camtrack.gui.time.monotonic", return_value=window.play_start + 5.25 / window._play_rate):
            window._play_tick()
        self.assertEqual(window.slider.value(), 4)
        self.assertEqual(window.play_direction, 1)
        window.stop_button.click()
        self.assertEqual(window.slider.value(), 3)
        self.assertEqual(window.play_direction, 0)
        window._seek(10)
        self.assertEqual(window.slider.value(), 10)

    def test_adjusted_playback_bounds_survive_save_and_can_be_cleared(self):
        window = self.window

        def choose(dialog):
            dialog.findChild(QSpinBox, "playbackStart").setValue(10)
            dialog.findChild(QSpinBox, "playbackEnd").setValue(8)
            self.assertEqual(dialog.findChild(QSpinBox, "playbackStart").value(), 8)
            return QDialog.DialogCode.Accepted

        with patch.object(QDialog, "exec", choose):
            window.playback_range_button.menu().actions()[0].trigger()
        self.assertEqual(window._playback_bounds(), (7, 7))

        def save_on_close():
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, QMessageBox):
                dialog.defaultButton().click()

        QTimer.singleShot(0, save_on_close)
        window.close_project_action.trigger()
        self.assertIsNone(window.project)
        saved = ShotProject.open(self.project.directory)
        self.assertEqual(saved.data["workspace"]["playback_range"], [7, 7])
        window.open_project(saved)
        self.assertEqual(window._playback_bounds(), (7, 7))
        self.assertTrue(window.playback_range_button.isChecked())
        window.reset_playback_range.trigger()
        self.assertEqual(window._playback_bounds(), (0, 11))
        self.assertIsNone(self.editor.error_timeline.playback_range)
        window._save_project()
        self.assertNotIn("playback_range", ShotProject.open(self.project.directory).data["workspace"])

    def test_display_passes_remain_independent_from_the_3d_view_and_restore(self):
        def evaluate(context, _node, _inputs):
            clip = Clip(context.project)
            pixels = np.ones((108, 192), np.float32)
            status = DepthStatus("meters", (1., 5.), 0, 11)
            return {
                "alpha": FrameStream("matte", clip, lambda _i, **_kw: MatteValue(pixels * .25)),
                "z": FrameStream("depth", clip, lambda _i, **_kw: DepthValue(pixels, pixels > 0, "meters", status.limits),
                                 depth_status=status),
            }

        passes = NodeType("test_viewport_passes", NodeSpec("Passes", outputs=(ALPHA, DEPTH)), evaluate)
        CATALOG.register(passes)
        self.addCleanup(CATALOG.unregister, passes.kind)
        editor, plate = self.editor, self.editor.plate
        graph = editor.graph
        self.assertTrue(editor.commit_graph(Graph((*graph.nodes, Node("passes", passes.kind, 225, 115)), graph.links)))
        self.choose_layout("split_scene")
        scene = editor._preview_3d
        self.wait_for(lambda: scene.isVisible() and not scene.canvas.image.isNull())
        scene_camera = scene._solution
        actions = {action.data(): action for action in plate.display_menu.actions() if action.isCheckable()}
        actions["alpha"].trigger()
        self.wait_for(lambda: plate.image.pixelColor(0, 0) == QColor(64, 64, 64))
        self.assertEqual(editor._mode, "split_scene")
        self.assertIs(scene._solution, scene_camera)
        actions["depth"].trigger()
        self.wait_for(lambda: plate.image.pixelColor(0, 0) == QColor(255, 255, 255))
        self.assertTrue(actions["depth"].isChecked() and scene.isVisible())

        scene.quad_button.setChecked(True)
        self.app.processEvents()
        top = scene.canvases["top"]
        self.assertIs(top.navigation.parentWidget(), top)
        self.assertIs(scene.canvas.navigation.parentWidget(), scene.canvas)
        self.assertIs(plate.navigation.parentWidget(), plate)
        before = scene._view.distance
        top.navigation_menu.actions()[1].trigger()
        self.assertGreater(scene._ortho["top"].zoom_factor, 1.)
        self.assertEqual(scene._view.distance, before)
        self.assertIsNone(plate._manual_scale)
        plate.marker_menu.size.setValue(11)
        plate.marker_menu.visible_action.setChecked(False)
        scene.point_menu.shape.setCurrentIndex(scene.point_menu.shape.findData("diamond"))
        self.assertEqual(scene.cloud_point_style(), {"shape": "diamond", "size_px": 5, "visible": True})
        self.assertEqual(plate.tracking_marker_style(), {"shape": "circle", "size_px": 11, "visible": False})
        self.window.save_action.trigger()
        self.window.open_project(ShotProject.open(self.project.directory))
        self.wait_for(lambda: plate.image.pixelColor(0, 0) == QColor(255, 255, 255))
        self.assertTrue(actions["depth"].isChecked() and scene.isVisible())
        self.assertEqual(plate.tracking_marker_style(), {"shape": "circle", "size_px": 11, "visible": False})
        self.assertEqual(scene.cloud_point_style(), {"shape": "diamond", "size_px": 5, "visible": True})
