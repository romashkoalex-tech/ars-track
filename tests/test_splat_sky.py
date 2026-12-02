import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack.spirula_training import _encode_sky_segments
from camtrack.splats import _read_image, _stage_dataset, _write_png


class SplatSkyTest(unittest.TestCase):
    def test_shared_dataset_keeps_sky_and_tracking_exclusions_distinct(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            plates, exclusions, cache = (root / name for name in ("plates", "exclusions", "cache"))
            plates.mkdir()
            exclusions.mkdir()
            size = 80, 48
            camera = {"model": "PINHOLE", "width": size[0], "height": size[1], "params": [55., 55., 40., 24.]}
            rgb = np.zeros((*size[::-1], 3), dtype=np.uint8)
            rgb[:17] = [250, 182, 60]
            ignored = np.full(size[::-1], 255, dtype=np.uint8)
            ignored[4:8, 4:8] = 0
            ignored[33:40, 16:22] = 0
            frames = []
            for index in range(0, 20, 5):
                name = f"{index:06d}.png"
                _write_png(plates / name, rgb)
                _write_png(exclusions / (name + ".png"), ignored)
                frames.append({"index": index, "plate_index": index, "file_name": name, "camera_id": "1",
                               "world_from_camera": np.eye(4).tolist(),
                               "observations": [(0, 24, 10, .1), (1, 24, 29 if index > 5 else 10, .1)]})
            solution = {"cameras": {"1": camera}, "points": [
                {"id": i, "xyz": (float(i), 0., 2.)} for i in range(10)
            ]}

            probability = np.zeros(size[::-1], dtype=np.float32)
            probability[:13] = .7
            probability[13:19] = .48
            probability[25:35, 28:38] = .48  # A disconnected low-confidence patch.
            datasets = [root / f"dataset-{i}" for i in range(2)]
            for i, dataset in enumerate(datasets):
                with patch("camtrack.splat_sky.load_sky_segmenter", return_value=lambda _: probability) as model:
                    views, stats = _stage_dataset(solution, plates, dataset, frames, exclusions, 80, 100, None,
                                                  None, sky_masks=root / f"sky-{i}", sky_cache=cache)
                    self.assertEqual(model.call_count, int(i == 0))
                self.assertEqual(stats["sky_seed_points_removed"], 1)
                self.assertGreater(stats["sky_excluded_pixels"], 0)
                with np.load(dataset / "initial.npz") as seeds:
                    np.testing.assert_array_equal(seeds["xyz"][:, 0], np.arange(1, 10))
                view = views[len(views) // 2]
                self.assertEqual(Path(view["sky"]).name, "000000.png")
                self.assertEqual(json.loads((dataset / "manifest.json").read_text())["frames"], views)
                sky = _read_image(dataset / view["sky"], cv2.IMREAD_GRAYSCALE) > 0
                keep = _read_image(dataset / view["mask"], cv2.IMREAD_GRAYSCALE) > 0
                self.assertFalse((sky & keep).any())
                self.assertFalse(sky[5, 5])
                self.assertFalse(keep[5, 5])
                self.assertTrue(sky[15, 24])
                self.assertTrue(keep[18, 24])
                self.assertTrue(keep[28, 34])
                np.testing.assert_array_equal(_read_image(dataset / view["image"], cv2.IMREAD_COLOR), rgb)
                self.assertTrue(_encode_sky_segments(dataset, views, None))
                segments = _read_image(dataset / view["mask"], cv2.IMREAD_GRAYSCALE)
                np.testing.assert_array_equal(segments == 128, sky)
                np.testing.assert_array_equal(segments == 255, keep)
