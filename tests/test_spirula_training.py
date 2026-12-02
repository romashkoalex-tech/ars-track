import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from camtrack.splats import _write_png
from camtrack.spirula_training import train_spirula


class SpirulaTrainingTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.dataset = self.work / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        self.rendered = self.work / "rendered"
        self.rendered.mkdir()
        self.views = []
        self.live = []
        for index, name in enumerate(("000001", "000002", "000000", "000004")):
            image = f"images/{name}.png"
            _write_png(self.dataset / image, np.full((8, 8, 3), 64 + index, dtype=np.uint8))
            self.views.append({
                "index": index, "plate_index": index + 20, "image": image, "mask": None, "size": [8, 8],
                "world_to_camera": np.eye(4).tolist(), "intrinsics": [[10, 0, 4], [0, 10, 4], [0, 0, 1]],
            })
        np.savez(self.dataset / "initial.npz", xyz=np.zeros((1, 3)), rgb=np.zeros((1, 3), dtype=np.uint8))

    def _native_output(self, command, _cwd, _log, _cancel, _progress, *, shift=0):
        self.options = dict(zip(command[3::2], command[4::2], strict=True))
        native = self.rendered / self.options["--output-dir-name"]
        native.mkdir()
        record = {"status": "completed", "final_step": 24, "final_checkpoint": True,
                  "spirula_version": "2026.11.27 (59da73c)", "device": "GPU", "backend": "vulkan",
                  "training_time_s": 1.125}
        (native / "run.json").write_text(json.dumps(record), encoding="utf-8")
        (native / "metrics.json").write_text('{"num_eval_images":1,"engine_vram":8.25}', encoding="utf-8")
        transform = np.eye(4)
        transform[0, 3] = shift
        (native / "scene_transform.json").write_text(
            json.dumps({"world_from_train": {"matrix_4x4": transform.tolist()}}), encoding="utf-8",
        )
        properties = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
        header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        header += "".join(f"property float {name}\n" for name in properties)
        (native / "native.ply").write_bytes((header + "end_header\n").encode("ascii") + bytes(4 * len(properties)))
        _write_png(native / "eval-render-00000.png", np.full((8, 8, 3), 66, dtype=np.uint8))

    def _train(self):
        return train_spirula(Path("spirula"), self.dataset, self.views, self.rendered, self.work / "spirula.log",
                             steps=24, max_splats=128, max_side=320, preset="preview", representation="2dgs",
                             progress=None, cancel=None, live=self.live.append)

    def test_publishes_central_holdout_and_passes_limits_to_vulkan_cli(self):
        with patch.dict(os.environ, {"SPIRULA_DEVICE": "Intel Graphics"}), patch(
                "camtrack.spirula_training._run_process", side_effect=self._native_output):
            record = self._train()
        self.assertEqual(self.options["--device"], "Intel Graphics")
        self.assertEqual(self.options["--primitive"], "2dgs")
        self.assertEqual(self.options["--num-iterations"], "24")
        self.assertEqual(self.options["--cap-max"], "128")
        self.assertEqual(self.options["--disable-viewer"], "1")
        self.assertEqual(self.options["--mask-mode"], "ignore")
        self.assertEqual(self.options["--eval-mode"], "interval")
        self.assertEqual(self.options["--eval-interval"], "4")
        images = self.dataset / "sparse" / "0" / "images.txt"
        self.assertTrue(images.read_text(encoding="utf-8").splitlines()[0].endswith(" 000000.png"))
        self.assertEqual(record["training_frames"], [0, 1, 3])
        self.assertEqual(record["preview_frame"], 22)
        self.assertEqual(record["preview_psnr"], 100)
        self.assertEqual(record["graphics_api"], "Vulkan")
        self.assertTrue((self.rendered / "scene.ply").is_file())
        preview = (self.rendered / "preview.png").read_bytes()
        self.assertEqual([(frame.index, frame.png) for frame in self.live], [(22, preview)])

    def test_rejects_world_transform_changes_before_publishing(self):
        with patch("camtrack.spirula_training._run_process",
                   side_effect=lambda *args: self._native_output(*args, shift=0.25)):
            with self.assertRaises(RuntimeError):
                self._train()
        self.assertFalse((self.rendered / "scene.ply").exists())
        self.assertFalse((self.rendered / "preview.png").exists())
        self.assertEqual(self.live, [])


if __name__ == "__main__":
    unittest.main()
