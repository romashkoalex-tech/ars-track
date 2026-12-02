"""Targeted checks for matching footage against rendered Gaussian scenes."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack.splat_refine import _render_frames, _subpixel_matches, refine_splats


class SplatRefinementTest(unittest.TestCase):
    def test_patch_flow_recovers_subpixel_translation_and_honors_control_mask(self):
        rng = np.random.default_rng(42)
        rendered = cv2.GaussianBlur(rng.integers(0, 256, (128, 160), dtype=np.uint8), (5, 5), .9)
        shift = np.array([.625, -.375], dtype=np.float32)
        warp = np.column_stack((np.eye(2), shift))
        plate = cv2.warpAffine(rendered, warp, (160, 128), flags=cv2.INTER_LINEAR)
        features = np.array([(x, y) for y in range(30, 100, 25) for x in range(35, 140, 25)], dtype=np.float32)
        valid = np.full(rendered.shape, 255, dtype=np.uint8)
        x, y = features[0].astype(int)
        valid[y - 4:y + 5, x - 4:x + 5] = 0

        indices, target = _subpixel_matches(rendered, plate, features, features, valid)

        np.testing.assert_array_equal(indices, np.arange(1, len(features)))
        np.testing.assert_allclose(target - features[indices], np.broadcast_to(shift, target.shape), atol=.12)

    def test_surface_refinement_requires_native_gsplat(self):
        with TemporaryDirectory() as directory:
            scene = Path(directory) / "scene.ply"
            scene.touch()
            scene.with_suffix(".json").write_text('{"representation":"2dgs"}', encoding="utf-8")
            with patch("camtrack.splat_refine.splats.find_gsplat_python", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "NVIDIA"):
                    refine_splats({}, scene.parent, scene)

    def test_failed_cuda_uses_separate_portable_render_for_3dgs(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            image = np.zeros((40, 80, 3), dtype=np.uint8)
            frames = [{"index": 1, "file_name": "frame.png", "camera_id": 1, "world_from_camera": np.eye(4)}]
            cameras = {"1": {"model": "PINHOLE", "width": 80, "height": 40, "params": [70., 70., 40., 20.]}}
            points = np.tile([0, 0, 3], (8, 1))

            def run(command, *_args, **kwargs):
                if "batch" in command:
                    (work / "1.npz").touch()  # The failed attempt must not be consumed by the fallback.
                    raise RuntimeError("CUDA unavailable")
                self.assertEqual(command[:5], [sys.executable, "-X", "utf8", "-m", "camtrack.splat_cpu_worker"])
                request = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                self.assertEqual(request["representation"], "3dgs")
                self.assertEqual(request["frames"][0]["raster_matrix"], request["frames"][0]["camera_matrix"])
                output = Path(request["output"])
                self.assertNotEqual(output, work)
                (output / "1.npz").touch()
                kwargs["observe"]()

            with (patch("camtrack.splat_refine._read_image", return_value=image),
                  patch("camtrack.splat_refine._run_process", side_effect=run) as render):
                jobs, backend, output = _render_frames(
                    work / "scene.ply", frames, work, cameras, work, 80, points, None, None,
                    gsplat_python=work / "python.exe", representation="3dgs"
                )
            self.assertEqual(render.call_count, 2)
            self.assertIn(1, jobs)
            self.assertEqual(backend, "cpu")
            self.assertTrue((output / "1.npz").is_file())


if __name__ == "__main__":
    unittest.main()
