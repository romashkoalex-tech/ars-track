import json
import math
from pathlib import Path
import re
import tempfile
import time
import unittest
from unittest.mock import patch
from threading import Event

import numpy as np
from PySide6.QtCore import QPoint, QSettings, Qt, QTimer
from PySide6.QtGui import QImage, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox

from qt_test_helpers import close_test_window, discard_workspace

from camtrack.alignment import SceneAlignment
from camtrack.exporter import export_shot
from camtrack.gui import MainWindow
from camtrack.i18n import Message
from camtrack.project import ShotProject
from camtrack.scene_cubes import CUBE_VERTICES, SceneCube, export_cubes, load_cubes
from camtrack.solver import project_points


def sample_shot(directory):
    points = {i: {"id": i, "xyz": xyz, "rgb": [220, 200, 180], "track_length": 3}
              for i, xyz in enumerate(([0, 0, 6], [2, 1, 7], [-1, 1, 8], [-2, -1, 6], [1, -1, 6]), 1)}
    lens = dict(model="PINHOLE", width=320, height=240, params=[250, 250, 160, 120])
    frames = [dict(index=i, time_seconds=i / 24, file_name=f"{i}.png") for i in range(3)]
    project = ShotProject(directory, dict(version=1, fps="24", title="Шот {A}", image_size=[320, 240], frames=frames))
    project.frames_dir.mkdir()
    plate = QImage(320, 240, QImage.Format.Format_RGB32)
    plate.fill(Qt.GlobalColor.darkGray)
    poses = []
    for frame in project.tracking_frames():
        plate.save(str(project.frames_dir / frame["file_name"]))
        pose = np.eye(4)
        pose[:3, 3] = [.15 * frame["index"], .2, 0]
        xy, _ = project_points(lens, pose, np.array([p["xyz"] for p in points.values()]))
        observations = [[i, *point.tolist(), 0.] for i, point in zip(points, xy)]
        poses.append(dict(frame, world_from_camera=pose.tolist(), camera_id=1, observations=observations,
                          median_error_px=0., p95_error_px=0.))
    solution = dict(frames=poses, points=list(points.values()), cameras={"1": lens}, image_size=[320, 240],
                    solve_token="full", summary=dict(registered_frames=3, total_frames=3))
    project.save_solution(solution)
    project.save_solution(dict(solution, solve_token="preview", summary=dict(solution["summary"], profile="preview")))
    project.data.update(solve_token="full", preview={"solve_token": "preview"})
    project.save()
    return project, solution, points


class SceneSettingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project, self.solution, self.points = sample_shot(self.root)
        self.store = str(self.root / "interface.ini")
        self.window = self.new_window()

    def new_window(self):
        window = MainWindow(settings=QSettings(self.store, QSettings.Format.IniFormat))
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.addCleanup(close_test_window, window)
        return window

    def choose(self, value):
        for submenu in self.window.settings_menu.actions():
            for action in submenu.menu().actions():
                if action.data() == value:
                    action.trigger()
                    self.assertTrue(action.isChecked())
                    return
        self.fail(f"Missing settings action {value}")

    def test_pair_rotation_and_restart_via_controls(self):
        w = self.window
        w.open_project(self.project)
        panel = w.scene_panel
        panel.axis_mode.setCurrentIndex(panel.axis_mode.findData("pairs"))
        panel.primary_axis.setCurrentIndex(panel.primary_axis.findData("Z"))
        for role, point in (("origin", 3), ("axis_start", 4), ("axis_end", 5)):
            panel.pick_buttons[role].click()
            w._select_track(point, "reference")
        panel.measure.setCurrentIndex(panel.measure.findData("axis_pair"))
        panel.distance.setValue(1.23)
        panel.apply_button.click()
        self.assertIsNotNone(w.alignment, panel.note.text())
        panel.angles[0].setValue(12.)
        np.testing.assert_allclose(w.alignment.world_points(self.points[3]["xyz"]), 0)
        w.quality_slider.setValue(0)
        self.assertTrue(w.preview_mode)
        w.quality_slider.setValue(w.quality_slider.maximum())
        self.assertFalse(w.preview_mode)
        self.assertIsNone(w.feature_size.currentData())
        self.assertEqual(w.scene_panel.angles[0].value(), 12.)
        self.choose("en")
        self.assertEqual(w.view_tabs.tabText(2), "Shot + 3D")
        self.assertEqual(w.cinema4d.text(), "Cinema 4D scene · C4D / Python")
        self.assertEqual(w.scene_view.mode_combo.findData("mesh"), -1)
        self.assertFalse(hasattr(w, "mesh_build"))
        reopen = self.new_window()
        reopen.open_project(ShotProject.open(self.root / "project.json"))
        self.assertEqual(reopen.scene_panel.rotation(), [12., 0., 0.])

    def test_numeric_endpoint_can_be_mixed_with_a_tracked_endpoint(self):
        w = self.window
        w.open_project(self.project)
        panel = w.scene_panel
        panel.axis_mode.setCurrentIndex(panel.axis_mode.findData("pairs"))
        panel.pick("axis_start")
        w._select_track(4, "reference")
        def fill_dialog():
            dialog = QApplication.activeModalWidget()
            for spin, value in zip(dialog.findChildren(QDoubleSpinBox), (3., -1., 6.)):
                spin.setValue(value)
            dialog.accept()
        QTimer.singleShot(0, fill_dialog)
        panel._enter_coordinates("axis_end")
        panel.apply_button.click()
        self.assertEqual(w.alignment.coordinates["axis_end"], [3., -1., 6.])
        self.assertEqual(w.alignment.picks, {"axis_start": 4})
        np.testing.assert_allclose(w.alignment.basis[0], [1., 0., 0.])

    def test_export_button_includes_cubes_only_when_requested(self):
        w = self.window
        w.open_project(self.project)
        self.assertFalse(w.export_cubes.isEnabled())
        w.cube_panel.add.click()
        self.assertTrue(w.export_cubes.isEnabled())
        for option in (w.blender_fbx, w.blender_native, w.after_effects, w.cinema4d,
                       w.export_plate, w.export_stmaps, w.export_cloud):
            option.setChecked(False)
        for enabled in (True, False):
            w.export_cubes.setChecked(enabled)
            with patch("camtrack.gui.QFileDialog.getExistingDirectory", return_value=str(self.root)):
                w.export_button.click()
            deadline = time.monotonic() + 5
            while w.threads and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.assertIsNone(w.threads)
            data = json.loads((w.recent_export / "camera.json").read_bytes())
            self.assertEqual("test_cubes" in data, enabled)
            self.assertEqual((w.recent_export / "test_cubes.obj").is_file(), enabled)

    def test_live_preferences_during_worker_and_restart(self):
        w = self.window
        w.open_project(self.project)
        w.slider.setValue(1)
        self.assertEqual((w.preferences.theme, w.preferences.language), ("dark", "ru"))
        release = Event()

        def work(progress, cancel):
            progress(Message("Проект · {0}", "Шот {A}"))
            release.wait(4.)

        w._start("Расчёт камеры", work, lambda _: None)
        try:
            deadline = time.monotonic() + 3
            while w.status.text() != "Проект · Шот {A}" and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.choose("en")
            self.choose("light")
            self.assertEqual(w.status.text(), "Project · Шот {A}")
            self.assertIn("Project · Шот {A}", w.log.toPlainText())
            self.assertEqual(w.settings_menu.title(), "Settings")
            self.assertEqual(w.tabs.tabText(1), "2D tracks")
            self.assertEqual(w.tabs.tabText(2), "Scene")
            self.assertEqual(w.mode.currentData(), "inspect")
            self.assertEqual(w.focal.specialValueText(), "Auto")
            self.assertEqual(w.slider.value(), 1)
            self.assertIsNotNone(w.threads)
            self.assertFalse(w.scene_panel.isEnabled())
            self.assertGreater(w.palette().color(QPalette.ColorRole.Window).lightness(), 200)
            self.assertTrue(w.clip_name.text().startswith("Шот {A}"))
        finally:
            release.set()
            deadline = time.monotonic() + 5
            while w.threads and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
        self.assertIsNone(w.threads)
        reopened = self.new_window()
        self.assertEqual((reopened.preferences.theme, reopened.preferences.language), ("light", "en"))
        theme_menu = next(action.menu() for action in w.settings_menu.actions() if action.menu().title() == "Theme")
        themes = {action.data(): action for action in theme_menu.actions()}
        for value, caption, window, accent in (
            ("graphite", "Graphite", "#191c22", "#ffac61"),
            ("slate", "Slate", "#162132", "#88bafe"),
            ("sage", "Sage", "#1a241f", "#98d2ae"),
            ("ink", "Ink", "#211c2c", "#c1a9ff"),
        ):
            with self.subTest(theme=value):
                self.choose(value)
                self.assertEqual(themes[value].text(), caption)
                self.assertEqual([key for key, action in themes.items() if action.isChecked()], [value])
                self.assertEqual(w.palette().color(QPalette.ColorRole.Window).name(), window)
                self.assertEqual(w.palette().color(QPalette.ColorRole.Accent).name(), accent)
        self.assertEqual(self.new_window().preferences.theme, "ink")
        self.choose("ru")
        self.choose("dark")
        self.assertIn("Медиана", w.frame_quality.text())
        self.assertEqual(w.status.text(), "Проект · Шот {A}")
        self.assertLess(w.palette().color(QPalette.ColorRole.Window).lightness(), 60)

    def test_plate_picking_persistence_and_independent_profiles(self):
        w = self.window
        w.open_project(self.project)
        raw_solution = self.project.solution_path().read_bytes()
        w.show()
        w.tabs.setCurrentWidget(w.scene_tab)
        self.app.processEvents()
        panel = w.scene_panel
        panel.measure.setCurrentIndex(panel.measure.findData("custom"))
        for role, obs in zip(("origin", "x", "y", "a", "b"), self.solution["frames"][0]["observations"]):
            panel.pick_buttons[role].click()
            at = w.plate._plot(w.plate._letterbox(), *obs[1:3])
            QTest.mouseClick(w.plate, Qt.MouseButton.LeftButton, pos=at.toPoint())
            self.assertEqual(panel.picks[role], obs[0])
        panel.unit.setCurrentIndex(panel.unit.findData("cm"))
        self.assertEqual(panel.distance.value(), 100.)
        panel.distance.setValue(200.)
        panel.apply_button.click()
        self.assertIsNotNone(w.alignment, panel.note.text())
        self.assertIs(w.plate.alignment, w.scene_view.canvas.alignment)
        saved = ShotProject.open(self.root).data["scene_alignment"]
        self.assertEqual((saved["distance"], saved["unit"]), (200., "cm"))
        self.assertEqual(self.project.solution_path().read_bytes(), raw_solution)
        w.solve_profile.setCurrentIndex(1)
        self.assertIsNone(w.alignment)
        w.solve_profile.setCurrentIndex(0)
        self.assertEqual(w.alignment.picks, saved["picks"])
        panel.picks["y"] = panel.picks["x"]
        panel.apply_button.click()
        self.assertEqual(ShotProject.open(self.root).data["scene_alignment"], saved)
        self.choose("en")
        self.assertIn("collinear", panel.note.text())
        reopened = self.new_window()
        reopened.open_project(ShotProject.open(self.root))
        self.assertEqual(reopened.scene_panel.draft(), saved)
        reopened.scene_panel.reset_button.click()
        self.assertNotIn("scene_alignment", ShotProject.open(self.root).data)

    def test_metric_coordinates_camera_projection_and_exports(self):
        picks = dict(origin=1, x=2, y=3, a=4, b=5)
        for value, unit in ((2000, "mm"), (200, "cm"), (2, "m")):
            alignment = SceneAlignment.from_settings(dict(picks=picks, scale_mode="custom", distance=value, unit=unit),
                                                     self.points)
            coords = alignment.world_points([p["xyz"] for p in self.points.values()])
            np.testing.assert_allclose(coords[0], 0)
            np.testing.assert_allclose(coords[1, 1:], 0, atol=1e-12)
            self.assertGreater(coords[1, 0], 0)
            self.assertGreater(coords[2, 1], 0)
            self.assertAlmostEqual(coords[2, 2], 0.)
            self.assertAlmostEqual(np.linalg.norm(coords[4] - coords[3]), 2)
            self.assertAlmostEqual(np.linalg.det(alignment.basis), 1.)
        self.solution["frames"][1]["world_from_camera"] = None
        result = export_shot(self.solution, self.project.frames_dir, self.root / "export", fps="24",
                             make_fbx=False, make_blend=False, make_ae=True, alignment=alignment)
        data = json.loads(Path(result["json"]).read_text(encoding="utf8"))
        self.assertEqual(data["axes"]["world_scale"], "meters")
        self.assertIsNone(data["frames"][1]["world_from_camera"])
        np.testing.assert_allclose([p["xyz"] for p in data["points"]], coords)
        for i in (0, 2):
            pose = np.array(data["frames"][i]["world_from_camera"])
            self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1.)
            image, front = project_points(data["cameras"]["1"], pose, coords)
            self.assertTrue(front.all())
            np.testing.assert_allclose(image, [o[1:3] for o in self.solution["frames"][i]["observations"]])
        script = Path(result["jsx"]).read_text(encoding="utf-8-sig")
        markers = json.loads(re.search(r"var markers = (\[.*?\]);", script, re.S)[1])
        ae = {track: pos for track, pos, _ in markers}
        np.testing.assert_allclose(ae[1], 0)
        self.assertAlmostEqual(math.dist(ae[4], ae[5]), 200.)
        self.assertEqual(self.solution["points"][0]["xyz"], [0, 0, 6])

    def test_cube_vertices_use_scene_axes_and_metric_units_after_recalibration(self):
        cube = SceneCube(9, self.points[2]["xyz"], (1., 2., 3.))
        for value, unit in ((3000, "mm"), (300, "cm"), (3, "m")):
            alignment = SceneAlignment.from_settings(
                dict(picks={"origin": 1, "a": 4, "b": 5}, rotation_deg=[30, 15, 83],
                     scale_mode="custom", distance=value, unit=unit), self.points)
            raw = cube.tracking_points(alignment)
            np.testing.assert_allclose(raw[8], self.points[2]["xyz"])
            np.testing.assert_allclose(raw[[1, 2, 4]] - raw[0], alignment.basis * np.array([[1], [2], [3]]))
            rotated = cube.with_display_value("rotation_deg", 2, 90., alignment)
            matrix = np.asarray(export_cubes([rotated], alignment)[0]["matrix"])
            np.testing.assert_allclose(matrix[:3, :3], np.array([[0, -2, 0], [1, 0, 0], [0, 0, 3]]) * alignment.scale,
                                       atol=1e-12)
            np.testing.assert_allclose(CUBE_VERTICES @ matrix[:3, :3].T + matrix[:3, 3],
                                       alignment.world_points(rotated.tracking_points(alignment)[:8]))
            posed = rotated.with_display_value("center", 0, value, alignment)
            resized = posed.with_display_value("dimensions", 1, value * .5, alignment)
            self.assertAlmostEqual(alignment.world_points(resized.center)[0], 3.)
            self.assertAlmostEqual(resized.dimensions[1] * alignment.scale, 1.5)
            self.assertEqual(resized.rotation_deg, (0., 0., 90.))
            self.assertEqual(resized.dimensions[0], cube.dimensions[0])

    def test_cube_inspector_legacy_picking_drag_and_profile_persistence(self):
        w = self.window
        self.project.data["anchors"] = {"1": .6}
        self.project.save()
        w.show()
        w.open_project(self.project)
        w.tabs.setCurrentWidget(w.scene_tab)
        self.app.processEvents()
        editor = w.cube_panel
        self.assertEqual(w.mode.findData("anchor"), -1)
        self.assertEqual([c.center for c in w.cubes], [tuple(self.points[1]["xyz"])])
        self.assertIn("anchors", ShotProject.open(self.root).data)
        # Pick the second cube's initial centre on the actual shot.
        editor.pick.click()
        self.assertTrue(w.plate.pick_reference)
        obs = self.solution["frames"][0]["observations"][1]
        at = w.plate._plot(w.plate._letterbox(), *obs[1:3]).toPoint()
        QTest.mouseClick(w.plate, Qt.MouseButton.LeftButton, pos=at)
        self.assertEqual(w.selected_cube, 2)
        self.assertEqual(w.cubes[-1].center, tuple(self.points[2]["xyz"]))
        self.assertFalse(editor.pick.isChecked())
        self.assertNotIn("anchors", ShotProject.open(self.root).data)
        editor.spins[1][2].setValue(-52.)
        editor.spins[2][1].setValue(.9)
        editor.spins[0][2].setValue(8.)
        self.assertEqual(w.cubes[-1].rotation_deg, (0., 0., -52.))
        self.assertEqual(w.cubes[-1].dimensions[1], .9)
        self.assertEqual(w.cubes[-1].center, (2., 1., 8.))
        # Pick the migrated first cube on the plate and move its X handle.
        obs = self.solution["frames"][0]["observations"][0]
        center = w.plate._plot(w.plate._letterbox(), *obs[1:3]).toPoint()
        w.plate.repaint()
        QTest.mouseClick(w.plate, Qt.MouseButton.LeftButton, pos=center)
        self.assertEqual(w.selected_cube, 1)
        w.plate.repaint()
        x_tip = next(tip.toPoint() for axis, _, _, tip in w.plate.cube_overlay.handles if axis == 0)
        before = self.project.data["test_cubes"][0]["center"]
        QTest.mousePress(w.plate, Qt.MouseButton.LeftButton, pos=x_tip)
        QTest.mouseMove(w.plate, x_tip + QPoint(32, 0))
        self.assertEqual(self.project.data["test_cubes"][0]["center"], before)
        QTest.mouseRelease(w.plate, Qt.MouseButton.LeftButton, pos=x_tip + QPoint(32, 0))
        self.assertGreater(w.cubes[0].center[0], before[0])
        self.assertEqual(w.cubes[0].center[1:], before[1:])
        self.assertEqual(ShotProject.open(self.root).data["test_cubes"][0]["center"], list(w.cubes[0].center))
        self.assertEqual(self.project.load_solution()["points"][0]["xyz"], self.points[1]["xyz"])

        w.view_tabs.setCurrentIndex(1)
        w.scene_view.quad_button.setChecked(True)
        canvas = w.scene_view.canvases["top"]
        deadline = time.monotonic() + 10
        while canvas.projection is None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertIsNotNone(canvas.projection)
        canvas.repaint()
        cube_center = canvas.project_to_widget(np.array([w.cubes[1].center]))[0][0].toPoint()
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=cube_center)
        self.assertEqual(w.selected_cube, 2)
        self.assertEqual(editor.objects.currentData(), 2)

        self.choose("en")
        self.assertEqual(editor.objects.currentText(), "Cube 2")
        original = [cube.record() for cube in w.cubes]
        w.solve_profile.setCurrentIndex(1)
        self.assertEqual(w.cubes, [])
        editor.add.click()
        self.assertEqual(len(w.cubes), 1)
        w.solve_profile.setCurrentIndex(0)
        self.assertEqual([cube.record() for cube in w.cubes], original)
        reopened = self.new_window()
        reopened.open_project(ShotProject.open(self.root))
        self.assertEqual([cube.record() for cube in reopened.cubes], original)
        reopened.cube_panel.objects.setCurrentIndex(reopened.cube_panel.objects.findData(1))
        reopened.cube_panel.remove.click()
        self.assertEqual([c.id for c in load_cubes(ShotProject.open(self.root).data, self.points)], [2])
        with discard_workspace(reopened):
            reopened._close_project()
        self.assertFalse(reopened.cube_panel.isEnabled())
        self.assertIsNone(reopened.selected_cube)
        self.assertFalse(reopened.plate.cube_overlay.shapes)

    def test_independent_origin_scale_and_duplicate_points(self):
        origin_only = SceneAlignment.from_settings({"picks": {"origin": 2}}, self.points)
        np.testing.assert_allclose(origin_only.basis, np.eye(3))
        np.testing.assert_allclose(origin_only.world_points(self.points[2]["xyz"]), 0)
        scale_only = SceneAlignment.from_settings(dict(picks={"a": 4, "b": 5}, unit="m", distance=6,
                                                      scale_mode="custom"), self.points)
        np.testing.assert_allclose(scale_only.origin, 0)
        self.assertEqual(scale_only.scale, 2.)
        with self.assertRaises(ValueError):
            SceneAlignment.from_settings(dict(picks={"a": 4, "b": 4}, unit="m", distance=6, scale_mode="custom"),
                                         self.points)
