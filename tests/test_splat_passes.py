import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from plyfile import PlyData, PlyElement

from camtrack.gsplat_render import pass_jobs, save_pass_buffers
from camtrack.splat_cpu_worker import CpuSplats
from camtrack.splat_passes import _clean_passes, render_views, validate_scene


def _frame(index):
    return {
        "index": index, "size": [31, 25], "lens_id": "1",
        "camera_matrix": [[30., 0., 15.], [0., 30., 12.], [0., 0., 1.]],
        "raster_matrix": [[30., 0., 15.5], [0., 30., 12.5], [0., 0., 1.]],
        "world_to_camera": np.eye(4).tolist(), "near": .01, "far": 10.,
    }


class SplatPassTest(unittest.TestCase):
    def test_surface_depth_respects_the_mask_without_modifying_rgb_or_opacity(self):
        frame = _frame(0)
        depth = np.full((25, 31), 2., dtype=np.float32)
        depth[:, 16:] = 5.
        depth[9, 6] = 8.  # An isolated spike with eight agreeing neighbors around it.
        depth[14, 16] = 0.  # A hole between two different surfaces.
        alpha = np.ones_like(depth)
        alpha[8, 8] = .35
        shot_mask = np.ones(depth.shape, dtype=bool)
        shot_mask[:, :4] = False
        rgb = np.full((*depth.shape, 3), 96, dtype=np.uint8)
        raw = {"depth": depth.copy(), "alpha": alpha.copy(), "rgb": rgb.copy()}
        clean = {key: value.copy() for key, value in raw.items()}
        _clean_passes(raw, frame, None, depth_only=False, depth_filter="raw", shot_mask=shot_mask)
        _clean_passes(clean, frame, None, depth_only=False, depth_filter="surface", shot_mask=shot_mask)

        self.assertEqual(raw["depth"][9, 6], 8.)
        self.assertEqual(clean["depth"][9, 6], 2.)
        self.assertEqual(clean["depth"][8, 8], 0.)
        self.assertEqual(clean["depth"][14, 16], 0.)
        self.assertEqual(tuple(clean["depth"][18, 15:17]), (2., 5.))
        self.assertFalse(clean["depth"][:, :4].any())
        np.testing.assert_array_equal(clean["alpha"], alpha)
        np.testing.assert_array_equal(clean["rgb"], rgb)
        self.assertFalse(clean["normal"][:, :4].any())

    def test_refined_legacy_camera_accepts_its_source_scene_in_passes(self):
        with TemporaryDirectory() as temporary:
            ply = Path(temporary) / "scene.ply"
            ply.touch()
            scene = SimpleNamespace(path=ply, clip=None, info={"source_solve_token": "original"})
            camera = SimpleNamespace(solution={"graph_signature": "refined", "splat_source_solve_token": "original"})
            validate_scene(camera, scene)
            camera.solution["splat_source_solve_token"] = "different"
            with self.assertRaises(ValueError):
                validate_scene(camera, scene)

    def test_cpu_occlusion_and_features_share_the_same_linear_depth_weights(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            ply = directory / "scene.ply"
            fields = ("x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1",
                      "rot_2", "rot_3", "f_dc_0", "f_dc_1", "f_dc_2")
            vertices = np.zeros(2, dtype=[(name, "<f4") for name in fields])
            # Far blue splat is stored first. Each contributes alpha 0.5 at pixel center.
            vertices["z"] = (4., 2.)
            for i in range(3):
                vertices[f"scale_{i}"] = np.log(.16)
            vertices["rot_0"] = 1.
            dc = .5 / .28209479177387814
            vertices["f_dc_0"] = (-dc, dc)
            vertices["f_dc_1"] = -dc
            vertices["f_dc_2"] = (dc, -dc)
            PlyData([PlyElement.describe(vertices, "vertex")], text=True).write(ply)
            feature_file = directory / "attrs.npz"
            np.savez(feature_file, features=np.array([[10., -2.], [3., 4.]], np.float32))
            result = CpuSplats(ply, feature_file).render(_frame(0), float_rgb=False)
            self.assertAlmostEqual(float(result["alpha"][12, 15]), .75, places=5)
            self.assertAlmostEqual(float(result["depth"][12, 15]), 8. / 3., places=5)
            np.testing.assert_array_equal(result["rgb"][12, 15], [170, 0, 85])
            np.testing.assert_allclose(result["features"][12, 15], [16. / 3., 2.], atol=1e-5)
            self.assertEqual(float(result["depth"][0, 0]), 0.)

    def test_cuda_devices_receive_disjoint_frames_and_publish_all_in_plate_order(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            cloud = directory / "scene.ply"
            cloud.touch()
            scene = SimpleNamespace(path=cloud, clip=None, info={"representation": "2dgs"})
            camera = SimpleNamespace(solution={})
            frames = [_frame(i) for i in (7, 8, 10, 12, 15)]
            devices = [{"name": "GPU 1", "index": 0}, {"name": "GPU 2", "index": 1}]
            jobs = {}

            def worker(command, _root, _log, _cancel, *, observe):
                request = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                self.assertTrue(request["streaming"])
                jobs[request["device"]] = []
                for frame, output in pass_jobs(request):
                    width, height = frame["size"]
                    jobs[request["device"]].append(frame["index"])
                    shape = height, width
                    arrays = {"alpha": np.ones(shape, np.float32), "depth": np.full(shape, 2., np.float32),
                              "rgb": np.zeros((*shape, 3), np.uint8), "normal": np.zeros((*shape, 3), np.float32)}
                    save_pass_buffers(output, arrays)
                    observe()

            with (patch("camtrack.splat_passes._prepare_views", return_value=(frames, {"1": None})),
                  patch("camtrack.splat_passes._cuda_devices", return_value=devices),
                  patch("camtrack.splat_passes.find_gsplat_python", return_value=Path("python.exe")),
                  patch("camtrack.splat_passes._run_process", side_effect=worker)):
                manifest = render_views(camera, scene, directory / "views")
            self.assertEqual(jobs, {0: [7, 10, 15], 1: [8, 12]})
            self.assertEqual(manifest["devices"], devices)
            self.assertEqual([frame["index"] for frame in manifest["frames"]], [7, 8, 10, 12, 15])
            self.assertEqual({int(path.stem) for path in (directory / "views").glob("*.npz")}, set(jobs[0] + jobs[1]))
