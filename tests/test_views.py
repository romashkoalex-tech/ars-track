"""Shot/3D synchronization, independent orthographic panes and the common transport."""

from itertools import product
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QSettings, QTimer, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from qt_test_helpers import close_test_window

from camtrack.gui import MainWindow
from camtrack.playback import read_plate
from camtrack.project import ShotProject
from camtrack.solver import project_points
from camtrack.splat_refine import find_splat_renderer
from camtrack.viewport_scene import ORTHO_AXES, OrbitView, ViewProjection, prepare_scene
from camtrack.viewport_worker import mesh_view_bounds, render_frame


def sample_project(directory):
    lens = dict(model="RADIAL", width=320, height=180, params=[190., 143.2, 87.7, .43, -.08])
    xyz = np.array([[-1., 0., 0.], [1., 0., 3.], [-2.2, -1., .1], [2.35, 1.1, .4], [0, .6, 1.5]])
    points = [dict(id=i, xyz=p.tolist(), rgb=[235, 65, 45], track_length=8) for i, p in enumerate(xyz)]
    frames = [dict(index=i, time_seconds=i / 24, file_name=f"{i:04}.png") for i in range(8)]
    project = ShotProject(directory, dict(version=1, fps="24", title="Контроль ракурса", image_size=[320, 180],
                                          solve_token="views", frames=frames))
    project.frames_dir.mkdir()
    poses = []
    for frame in project.tracking_frames():
        i = frame["index"]
        plate = QImage(320, 180, QImage.Format.Format_RGB32)
        plate.fill(0xff303030 + i * 0x10101)
        plate.save(str(project.frame_path(i)))
        pose = np.eye(4)
        pose[:3, 3] = [.04 * i, 0., -4.]
        xy, _ = project_points(lens, pose, xyz)
        valid = i != 4
        poses.append(dict(frame, world_from_camera=pose.tolist() if valid else None, camera_id=1 if valid else None,
                          observations=[[j, *v.tolist(), 0.] for j, v in enumerate(xy)] if valid else [],
                          median_error_px=0. if valid else None, p95_error_px=0. if valid else None))
    project.save_solution(dict(cameras={"1": lens}, image_size=[320, 180], points=points, frames=poses,
                               solve_token="views", summary=dict(registered_frames=7, total_frames=8)))
    project.save()
    return project


def make_splats(path):
    names = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    with path.open("wb") as out:
        out.write(("ply\nformat binary_little_endian 1.0\nelement vertex 2\n" +
                   "".join("property float " + field + "\n" for field in names) + "end_header\n").encode())
        for x, z in [(-1, 0), (1, 3)]:
            np.asarray([x, 0, z, 0, 0, 0, 1.5, -1.6, -1.6, 4, *np.log([.095, .05, .07]), .96, .1, .12, .2],
                       dtype="<f4").tofile(out)


class MeshFitTest(unittest.TestCase):
    def test_focus_uses_main_surface_when_a_distant_tail_dominates_the_fit(self):
        rng = np.random.default_rng(17)
        main = rng.uniform((-4., -2., -1.), (4., 2., 1.), (1000, 3))
        far = rng.uniform((33., -1., 84.), (40., 1., 101.), (130, 3))
        np.testing.assert_allclose(mesh_view_bounds(np.vstack((main, far))), mesh_view_bounds(main))

    def test_extended_mesh_keeps_its_normal_bounds(self):
        x = np.linspace(-250., 250., 1200)
        points = np.column_stack((x, np.cos(x), np.sin(x)))
        np.testing.assert_allclose(mesh_view_bounds(points), np.percentile(points, (3, 97), axis=0))

    def test_zero_readback_is_retried_after_the_first_frame(self):
        a, b = (np.full((4, 4, 3), value, dtype=np.uint8) for value in (61, 82))
        empty = np.zeros_like(a)
        renderer = Mock()
        renderer.render_to_image.side_effect = (a, empty, empty, b)
        np.testing.assert_array_equal(render_frame(renderer, retry_empty=True), a)
        np.testing.assert_array_equal(render_frame(renderer, retry_empty=True), b)
        self.assertEqual(renderer.render_to_image.call_count, 4)

    def test_telephoto_mesh_fits_short_and_wide_viewports(self):
        camera = dict(model="SIMPLE_RADIAL", width=480, height=854, params=[1484., 238., 431., -.17])
        scene = prepare_scene(dict(image_size=(480, 854), cameras={"1": camera},
                                   frames=[dict(camera_id=1, world_from_camera=np.eye(4))]))
        lower, upper = np.array([[-.42, -1.2, -.4], [.42, 1.2, .4]])
        scene.pivot = (lower + upper) / 2
        scene.radius = np.linalg.norm(upper - lower) / 2
        scene.distance = 2.8 * scene.radius
        corners = np.asarray(tuple(product(*zip(lower, upper))))
        orbit = OrbitView(scene)

        wide = (1022, 144)
        before, _ = ViewProjection(*orbit.camera(wide, wide), wide).project(corners)
        self.assertTrue((before[:, 1] < 0).any())

        orbit.fit_bounds(lower, upper)
        for size in (wide, (540, 226), (200, 500)):
            with self.subTest(size=size):
                pixels, visible = ViewProjection(*orbit.camera(size, size), size).project(corners)
                self.assertTrue(visible.all())
                self.assertTrue((pixels > np.asarray(size) * .12).all())
                self.assertTrue((pixels < np.asarray(size) * .88).all())


class ViewsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.project = sample_project(self.root)
        self.window = w = MainWindow(settings=QSettings(str(self.root/"prefs.ini"), QSettings.Format.IniFormat))
        self.addCleanup(close_test_window, w)
        w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        w.show()
        w.open_project(self.project)
        self.view = w.scene_view

    def wait(self, condition, seconds=12):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            self.assertFalse(self.view._gpu_error or self.view._cpu_error, str(self.view._gpu_error or self.view._cpu_error))
            if condition():
                return
            time.sleep(.005)
        self.fail("Timed out waiting for interactive views")

    def rendered(self):
        v = self.view
        return (not v._dirty and not v._drawing and not v._gpu_busy and not v._timer.isActive()
                and all(not c.image.isNull() for c in v.canvases.values() if c.isVisible()))

    def test_split_layout_distorted_shot_sync_and_independent_views(self):
        w, v = self.window, self.view
        w.view_tabs.setCurrentIndex(2)
        self.wait(self.rendered)
        self.assertLessEqual(abs(w.plate.mapToGlobal(QPoint()).y() - v.canvas.mapToGlobal(QPoint()).y()), 1)
        self.assertLessEqual(abs(w.plate.height() - v.canvas.height()), 1)
        v.quad_button.setChecked(True)
        for width, height in ((1300, 830), (1000, 750)):
            w.resize(width, height)
            self.wait(self.rendered)
            left, right = w.split_view.sizes()
            self.assertLess(abs(left-right), 3)
            self.assertGreaterEqual(min(left, right), 280)
            self.assertTrue(w.plate.isVisible() and w.slider.isVisible() and w.play.isVisible())
            self.assertTrue(all(c.width() >= 130 and c.height() >= 80 for c in v.canvases.values()))
        self.assertTrue(v.follow_button.isChecked())
        self.assertEqual(v.displayed_shot_index(), 0)
        w.slider.setValue(2)
        self.assertEqual(w.plate.frame["plate_index"], v.displayed_shot_index())
        self.wait(lambda: self.rendered() and v.displayed_shot_index() == 2)
        self.assertEqual(w.plate.frame["plate_index"], 2)
        view = v.canvas.projection
        xy = np.array([p["xyz"] for p in w.points.values()])
        coords, valid = view.project(xy)
        measured, front = project_points(w.plate.camera, w.plate.frame["world_from_camera"], xy)
        canvas = np.asarray(v._canvas_size())
        fit = min(canvas/[320, 180])
        expected = (measured * fit + (canvas - fit * np.array([320, 180]))/2) * (view.size/canvas) - .5
        np.testing.assert_allclose(coords[valid & front], expected[valid & front], atol=1e-8)
        self.assertIsNotNone(view.lens.maps)
        self.assertGreater(view.lens.rect[1], 0)
        self.assertLess(view.lens.rect[3], view.size[1])

        old = {n: c.projection for n, c in v.canvases.items()}
        v._zoom("top", 2)
        side = v.canvases["right"]
        QTest.mousePress(side, Qt.MouseButton.RightButton, pos=QPoint(40, 45))
        QTest.mouseMove(side, QPoint(53, 41))
        QTest.mouseRelease(side, Qt.MouseButton.RightButton, pos=QPoint(53, 41))
        self.wait(self.rendered)
        for name in ORTHO_AXES:
            self.assertTrue(v.canvases[name].projection.orthographic)
            np.testing.assert_allclose(v.canvases[name].projection.extrinsic[:3, :3], ORTHO_AXES[name])
        self.assertIs(v.canvases["front"].projection, old["front"])
        self.assertIs(v.canvas.projection, old["perspective"])
        self.assertGreater(v._ortho["top"].zoom_factor, 1.)
        self.assertGreater(np.linalg.norm(v._ortho["right"].pan), 0.)
        w.plate_grid.click()
        self.assertTrue(w.plate.show_grid and all(c.grid for c in v.canvases.values()))
        w.slider.setValue(3)
        w.slider.setValue(4)
        self.wait(lambda: w._displayed_index == 4 and not v._drawing and not v._dirty)
        self.assertTrue(v.canvas.image.isNull())
        self.assertIsNone(w.plate.frame["world_from_camera"])
        self.assertFalse(v.canvases["top"].image.isNull())
        w.view_tabs.setCurrentIndex(1)
        self.assertTrue(w.slider.isVisible())
        w.view_tabs.setCurrentIndex(0)
        self.assertIs(w.plate_panel.parentWidget(), w.single_plate)

    def test_reverse_loop_pause_step_and_range_changes(self):
        w = self.window
        w._choose_range(1, 6)
        w._seek(5)
        w.loop_button.setChecked(True)
        w.play.click()
        w.play_start = time.monotonic() - 3.2/24
        w._play_tick()
        self.assertEqual(w.slider.value(), 2)
        w.pause_button.click()
        self.assertFalse(w.timer.isActive())
        w.reverse_play.click()
        w.play_start = time.monotonic() - 3.2/24
        w._play_tick()
        self.assertEqual(w.slider.value(), 5)
        w._choose_range(2, 5)
        self.assertFalse(w.timer.isActive())
        self.assertFalse(w.play.isChecked() or w.reverse_play.isChecked() or w.pause_button.isEnabled())
        w.stop_button.click()
        self.assertEqual(w.slider.value(), 2)
        w.forward.click()
        self.assertEqual(w.slider.value(), 3)
        w.loop_button.setChecked(False)
        w.reverse_play.click()
        w.play_start = time.monotonic() - .9
        w._play_tick()
        self.assertEqual(w.slider.value(), 2)
        self.assertFalse(w.timer.isActive())

    def test_split_pause_and_seek_supersede_slow_plate(self):
        w, v = self.window, self.view
        w.view_tabs.setCurrentIndex(2)
        self.wait(lambda: self.rendered() and v.displayed_shot_index() == 0)
        entered, resume = Event(), Event()
        requested = self.project.frame_path(1)

        def slow_plate(path, size):
            if path == requested:
                entered.set()
                resume.wait(10)
            return read_plate(path, size)

        painted = []
        v.shot_presented.connect(painted.append)
        with patch("camtrack.playback.read_plate", slow_plate):
            try:
                w._seek(1)
                self.wait(entered.is_set)
                self.assertEqual(w._displayed_index, 0)
                self.assertEqual(v.displayed_shot_index(), 0)
                heartbeat = []
                QTimer.singleShot(1, lambda: heartbeat.append(True))
                self.wait(lambda: bool(heartbeat))
                mask = np.ones((180, 320), np.uint8) * 255
                mask[40:65, 80:105] = 0
                w._save_mask(mask)
                np.testing.assert_array_equal(self.project.load_mask(0), mask)
                self.assertFalse(self.project.mask_path(1).exists())
                w.play.click()
                w.pause_button.click()
                self.assertEqual(w.slider.value(), 0)
                w._seek(3)
                w._seek(2)
            finally:
                resume.set()
        self.wait(lambda: self.rendered() and v.displayed_shot_index() == 2)
        self.assertEqual(w.plate.frame["plate_index"], 2)
        self.assertNotIn(1, painted)
        self.assertNotIn(3, painted)

    @unittest.skipUnless(find_splat_renderer(), "The isolated Open3D runtime is optional")
    def test_cropped_gaussian_image_projects_back_to_plate(self):
        w, v = self.window, self.view
        ply = self.root / "shot.ply"
        make_splats(ply)
        self.project.set_splats(dict(ply=str(ply), gaussians=2, steps=1))
        w.open_project(self.project)
        w.view_tabs.setCurrentIndex(2)
        self.wait(lambda: self.rendered() and v.displayed_shot_index() == 0 and v._gpu_framed)
        view = v.canvas.projection
        self.assertEqual(view.frame_size, (320, 180))
        self.assertEqual(view.lens.rect, (0, 0, *view.size))
        xyz = np.array([[-1., 0., 0.], [1., 0., 3.]])
        widget_xy, visible = v.canvas.project_to_widget(xyz)
        measured, _ = project_points(w.plate.camera, w.plate.frame["world_from_camera"], xyz)
        rect = v.canvas.image_rect()
        np.testing.assert_allclose([[pt.x(), pt.y()] for pt in widget_xy],
                                   measured * (rect.width()/320, rect.height()/180) + (rect.x(), rect.y()), atol=1e-8)
        self.assertTrue(visible.all())
        image = v.canvas.image
        rgb = np.asarray(image.bits()).reshape(image.height(), image.bytesPerLine())[:, :image.width()*3]
        rgb = rgb.reshape(image.height(), image.width(), 3).astype(float)
        count, _, stats, centers = cv2.connectedComponentsWithStats((rgb[:, :, 0] - rgb[:, :, 1] > 40).astype(np.uint8))
        blobs = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 1]
        self.assertEqual(len(blobs), 2)
        expected, _ = view.project(xyz)
        np.testing.assert_allclose(centers[sorted(blobs, key=lambda i: centers[i, 0])], expected, atol=1.25)
        frame = w._solved_frame(1)
        camera = w.solution["cameras"]["1"]
        v.prepare_next_shot(frame, camera)
        self.wait(lambda: v._prepared_shot is not None)
        self.assertEqual(v.displayed_shot_index(), 0)
        v.splat_size.setValue(115)
        self.assertIsNone(v._prepared_shot)
        self.wait(self.rendered)
        v.prepare_next_shot(frame, camera)
        self.wait(lambda: v._prepared_shot is not None)
        expected_image = v._prepared_shot[3].cacheKey()
        w._seek(1)
        self.wait(lambda: w._displayed_index == 1 and v.displayed_shot_index() == 1)
        self.assertEqual(v.canvas.image.cacheKey(), expected_image)

    @unittest.skipUnless(find_splat_renderer(), "The isolated Open3D runtime is optional")
    def test_gaussian_in_each_pane(self):
        w, v = self.window, self.view
        ply = self.root / "reference.ply"
        make_splats(ply)
        self.project.set_splats(dict(ply=str(ply), gaussians=2, steps=1))
        self.project.save()
        w.open_project(self.project)
        w.view_tabs.setCurrentIndex(2)
        v.quad_button.setChecked(True)
        self.wait(self.rendered)
        self.assertEqual(v._gpu_count, 2)
        top = v.canvases["top"]
        image = top.image
        rgb = np.asarray(image.bits()).reshape(image.height(), image.bytesPerLine())[:, :image.width()*3]
        rgb = rgb.reshape(image.height(), image.width(), 3).astype(float)
        mask = (rgb[:, :, 0] - rgb[:, :, 1] > 40).astype(np.uint8)
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        blobs = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 5]
        self.assertEqual(len(blobs), 2)
        expected, _ = top.projection.project(np.array([[-1, 0, 0], [1, 0, 3]]))
        actual = sorted(blobs, key=lambda i: centers[i, 0])
        np.testing.assert_allclose(centers[actual], expected, atol=.75)
        self.assertLessEqual(abs(stats[actual[0], cv2.CC_STAT_WIDTH] - stats[actual[1], cv2.CC_STAT_WIDTH]), 2)
        self.assertTrue(all(c.projection is not None for c in v.canvases.values()))
        w.slider.setValue(6)
        self.wait(lambda: self.rendered() and v.displayed_shot_index() == 6)
        self.assertEqual(w.plate.frame["plate_index"], 6)
