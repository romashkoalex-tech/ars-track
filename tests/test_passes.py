"""Verify the frame numbering, projection and export data for VFX passes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import OpenEXR

from camtrack.depth import _fit_scene_scale
from camtrack.exporter import export_shot, _lens
from camtrack.matte import MatteTake, ObjectMatte, load_mattes, matte_path, matte_root, save_mattes
from camtrack.project import ShotProject


class PassesTest(unittest.TestCase):
    def test_video_depth_uses_export_optics_and_survives_a_missing_pose(self):
        camera = {"model": "SIMPLE_RADIAL", "width": 80, "height": 48, "params": [55., 33., 20., .1]}
        lens = _lens(camera)
        frames = [
            {"index": 0, "plate_index": 7, "file_name": "7.png", "camera_id": 1,
             "world_from_camera": np.eye(4).tolist()},
            {"index": 1, "plate_index": 8, "file_name": "8.png", "camera_id": None, "world_from_camera": None},
        ]
        solution = {"cameras": {"1": camera}, "image_size": [80, 48], "frames": frames}
        ground = np.tile(np.linspace(.5, 4, 40, dtype=np.float32), (24, 1))
        inference = np.stack((ground, ground))
        x, y = lens.undistort_map()
        valid = (x >= -.5) & (x < 79.5) & (y >= -.5) & (y < 47.5)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("camtrack.depth._infer", return_value=(inference, {"device": "cuda"})):
                export = export_shot(solution, root, root / "export", fps="24", make_fbx=False,
                                     make_blend=False, make_depth=True)
            data = json.loads(Path(export["json"]).read_text("utf-8"))
            self.assertEqual(data["depth"]["units"], "relative")
            self.assertEqual(data["depth"]["uncalibrated_plate_indices"], [])
            self.assertEqual(data["coverage"]["unregistered_plate_indices"], [8])
            for index in (7, 8):
                with OpenEXR.File(str(Path(export["depth"]) / f"{index:06d}.exr"), separate_channels=True) as image:
                    channels = image.channels()
                    z, coverage = channels["Z"].pixels, channels["coverage"].pixels
                    self.assertEqual(z.dtype, np.float32)
                    self.assertEqual(coverage.dtype, np.float16)
                    np.testing.assert_array_equal(coverage, valid)
                    self.assertTrue((z[valid] > 0).all())
                    self.assertTrue((z[~valid] == 0).all())
                    self.assertGreater(z[24, 20], z[24, 60])

    def test_scene_scale_requires_support_for_a_positive_depth_fit(self):
        true_z = np.geomspace(2, 20, 200)
        scores = (1. / true_z - .025) / .065
        landmarks = true_z.copy()
        landmarks[::6] *= 2
        fitted = _fit_scene_scale(scores, landmarks, metric=True)
        self.assertEqual(fitted.units, "meters")
        np.testing.assert_allclose(fitted.linear_depth(scores), true_z, rtol=.025)
        self.assertIsNone(_fit_scene_scale(scores[::-1], true_z, metric=True))

    def test_matte_roundtrip_and_rectification_use_plate_indices(self):
        camera = {"model": "SIMPLE_RADIAL", "width": 80, "height": 48, "params": [55., 33., 20., .15]}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            shot = ShotProject(root, {"fps": "24000/1001", "image_size": [80, 48],
                                      "frames": [{"index": i, "file_name": f"{i}.png"} for i in range(5)]})
            obj = ObjectMatte.new("Front / object").with_point(3, 29, 20, True)
            take = MatteTake("a" * 32, 3, 4, obj.signature(3, 4), False)
            save_mattes(shot, [ObjectMatte(obj.id, obj.name, obj.points, take)])
            loaded, = load_mattes(shot)
            self.assertTrue(loaded.matches(3, 4))
            self.assertFalse(loaded.with_point(4, 30, 20, True).matches(3, 4))

            alpha = np.zeros((48, 80), dtype=np.uint16)
            alpha[10:32, 20:48] = 65535
            for index in (3, 4):
                path = matte_path(matte_root(shot), loaded, index)
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imencode(".png", alpha)[1].tofile(path)
            frames = [{"index": i, "plate_index": i + 3, "file_name": f"{i + 3}.png",
                       "camera_id": 1, "world_from_camera": np.eye(4).tolist()} for i in range(2)]
            solution = {"cameras": {"1": camera}, "image_size": [80, 48], "frames": frames}
            export = export_shot(solution, shot.frames_dir, root / "export", fps=shot.fps, make_fbx=False,
                                 make_blend=False, mattes=(loaded,), matte_root=matte_root(shot))
            data = json.loads(Path(export["json"]).read_text("utf-8"))
            self.assertEqual(data["mattes"]["space"], "undistorted")
            self.assertEqual(data["tracking_range"], [3, 4])
            sequence = data["mattes"]["objects"][0]["sequence"]
            exported = root / "export" / sequence.format(plate_index=3)
            pixels = cv2.imdecode(np.fromfile(exported, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            expected = cv2.remap(alpha, *_lens(camera).undistort_map(), cv2.INTER_LINEAR)
            np.testing.assert_array_equal(pixels, expected)
            self.assertTrue((root / "export" / sequence.format(plate_index=4)).is_file())
            self.assertFalse(shot.masks_dir.exists())
