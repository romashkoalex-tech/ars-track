from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack.matte import MatteTake, ObjectMatte, export_original_matte, matte_path, matte_root, matte_runtime, matte_take_recipe_path, render_matte
from camtrack.matte_prompts import rasterize_strokes, sam31_anchor_points
from camtrack.nodes.matte import save_take_recipe, take_matches_recipe
from camtrack.project import ShotProject


class Sam31MatteIntegrationTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        frames = [{"index": index, "file_name": f"{index:06d}.png", "time_seconds": index / 24}
                  for index in range(4)]
        self.project = ShotProject(Path(temporary.name), {
            "version": 1, "title": "Проверка SAM 3.1", "fps": "24",
            "image_size": [30, 20], "frames": frames,
        })
        self.project.frames_dir.mkdir()
        self.object = ObjectMatte.new("Актёр")
        self.alpha = np.full((20, 30), 32768, dtype=np.uint16)

    def test_text_only_renders_through_an_independent_worker(self):
        def worker(command, cwd, *_args, **_kwargs):
            self.assertEqual(Path(command[-2]).name, "sam31_worker.py")
            manifest = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
            self.assertEqual((manifest["first"], manifest["output_range"]), (1, [0, 1]))
            self.assertEqual((manifest["text_prompt"], manifest["text_frame"]), ("person", 0))
            self.assertEqual(manifest["regions"], [])
            self.assertEqual(manifest["frames"], [str(self.project.frame_path(i)) for i in (1, 2)])
            (cwd / "alpha").mkdir()
            for i in (1, 2):
                payload = cv2.imencode(".png", self.alpha)[1]
                payload.tofile(cwd / "alpha" / f"{i:06d}.png")

        with (patch("camtrack.matte.matte_runtime", return_value=("python", "checkpoint")) as runtime,
              patch("camtrack.matte._run_process", side_effect=worker)):
            rendered = render_matte(self.project, self.object, (1, 2), engine="sam31", text_prompt=" person ")
        runtime.assert_called_once_with("sam31")
        self.assertTrue(rendered.matches(1, 2))
        path = matte_path(matte_root(self.project), rendered, 2)
        actual = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(actual, self.alpha)
        matte_take_recipe_path(matte_root(self.project), rendered).write_text('{"engine": "sam31"}', encoding="utf-8")
        exported = self.project.directory / "matte-export"
        export_original_matte(self.project, rendered, (1, 2), exported)
        metadata = json.loads((exported / "mattes.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["model"], "sam3.1_multiplex")
        self.assertEqual(metadata["objects"][0]["model"], "sam3.1_multiplex")

    def test_missing_sam31_setup_never_uses_sam2(self):
        object_with_point = self.object.with_point(1, 14., 8., True)
        with (patch("camtrack.matte.matte_runtime", return_value=None) as runtime,
              patch("camtrack.matte._run_process") as launch,
              self.assertRaisesRegex(RuntimeError, "Setup-SAM31.ps1")):
            render_matte(self.project, object_with_point, (1, 2), engine="sam31")
        runtime.assert_called_once_with("sam31")
        launch.assert_not_called()

    def test_incomplete_checkpoint_disables_only_sam31(self):
        root = self.project.directory
        weights = root / ".runtime/models/sam3.1_multiplex.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"partial")
        weights.with_name("sam2.1_hiera_tiny.pt").touch()
        with (patch("camtrack.matte.ROOT", root), patch.dict("camtrack.matte.os.environ", {"ARS_TRACK_SAM31_WEIGHTS": ""}),
              patch("camtrack.matte.find_runtime_python", return_value=root / "sam31/python.exe"),
              patch("camtrack.matte.find_pass_python", return_value=root / "passes/python.exe")):
            self.assertIsNone(matte_runtime("sam31"))
            self.assertIsNotNone(matte_runtime())

    def test_brush_mask_and_thin_strokes_keep_distinct_roles_at_an_anchor(self):
        obj = self.object.with_stroke(1, [(0, 6), (8, 6)], 2, True, "brush")
        obj = obj.with_stroke(1, [(8, 6)], 1, False, "brush")
        obj = obj.with_stroke(1, [(2, 12), (27, 12)], 0, True)
        obj = obj.with_stroke(1, [(14, 12), (23, 12)], 0, False)
        gestures = [stroke.record() for stroke in obj.strokes[1]]
        size = tuple(self.project.image_size)
        marks = rasterize_strokes(gestures[:2], size, size)
        self.assertEqual((marks[6, 0], marks[4, 4], marks[6, 8]), (1, 1, 2))
        anchors, labels = sam31_anchor_points([(8, 6, 1)], gestures, size, size)
        anchors = anchors * size - .5
        np.testing.assert_allclose(anchors[0], (8, 6), atol=.001)
        self.assertEqual(labels[0], 1)
        line = anchors[1:, 0]
        covered = (line >= 14) & (line <= 23)
        self.assertTrue(covered.any())
        self.assertTrue(np.all(labels[1:][covered] == 0))
        self.assertTrue(np.all(labels[1:][~covered] == 1))

    def test_only_drawn_sam31_takes_require_the_updated_recipe(self):
        root = matte_root(self.project)
        obj = self.object.with_stroke(1, [(3, 3), (15, 9)], 2, True, "brush")
        obj = replace(obj, take=MatteTake("a" * 32, 0, 3, obj.signature(0, 3), False))
        recipe = {"engine": "sam31", "text_prompt": "", "refine": False, "edge_width": 0}
        path = matte_take_recipe_path(root, obj)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(recipe), encoding="utf-8")
        self.assertFalse(take_matches_recipe(root, obj, recipe))
        self.assertTrue(take_matches_recipe(root, replace(obj, strokes={}), recipe))
        save_take_recipe(root, obj, recipe)
        self.assertTrue(take_matches_recipe(root, obj, recipe))
        text = {**recipe, "text_prompt": "person"}
        save_take_recipe(root, obj, text)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), text)
        self.assertTrue(take_matches_recipe(root, obj, text))

    def test_rebuilding_a_stale_take_includes_the_saved_and_pending_regions(self):
        original = self.object.with_stroke(1, [(3, 3), (15, 9)], 2, True, "brush")
        take = MatteTake("a" * 32, 0, 1, original.signature(0, 1), False)
        pending = replace(original, take=take).begin_region()
        pending = pending.with_stroke(2, [(17, 5), (23, 9)], 0, True)
        pending = pending.with_stroke(2, [(7, 5)], 0, False)

        def worker(command, cwd, *_args, **_kwargs):
            manifest = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
            base, region = manifest["regions"]
            self.assertEqual((base["first"], base["last"], list(base["strokes"])), (0, 2, ["1"]))
            self.assertEqual((region["first"], region["last"], list(region["strokes"])), (1, 2, ["2"]))
            self.assertEqual([stroke["positive"] for stroke in region["strokes"]["2"]], [True, False])
            (cwd / "alpha").mkdir()
            for index in range(3):
                (cwd / "alpha" / f"{index:06d}.png").write_bytes(cv2.imencode(".png", self.alpha)[1].tobytes())

        with (patch("camtrack.matte.matte_runtime", return_value=("python", "checkpoint")),
              patch("camtrack.matte._run_process", side_effect=worker)):
            result = render_matte(self.project, pending, (1, 2), engine="sam31", rebuild_take=True)
        self.assertTrue(result.matches(0, 2))
        self.assertEqual(result.strokes, original.strokes)
        self.assertEqual(result.regions[0].prompts, pending.pending_region)
        self.assertFalse(result.adding_region)
