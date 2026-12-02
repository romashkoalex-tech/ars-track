"""Keep interactive matte drafts and finished additive takes independent."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack.matte import MatteTake, ObjectMatte, load_mattes, matte_path, matte_root, render_matte, save_mattes
from camtrack.matte_edit import (
    BrushStroke, MatteProcessor, ObjectEdits, RefinedPatch, load_edits, read_alpha, save_edits, write_alpha,
)
from camtrack.project import ShotProject


class MattePromptsTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        frames = [{"index": index, "file_name": f"{index}.png"} for index in range(4)]
        self.shot = ShotProject(folder / "shot", {"fps": "24", "frames": frames, "image_size": [40, 24]})
        self.root = matte_root(self.shot)
        self.initial = ObjectMatte.new("Original").with_point(1, 10, 12, True)
        self.baseline = np.zeros((24, 40), dtype=np.uint16)
        self.baseline[7:17, 4:17] = 36000
        take = MatteTake("a" * 32, 0, 3, self.initial.signature(0, 3), False)
        self.initial = replace(self.initial, take=take)
        for index in range(4):
            path = matte_path(self.root, self.initial, index)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_alpha(path, self.baseline)
        save_mattes(self.shot, [self.initial])

    def test_old_signature_and_points_survive_inactive_region_edits(self):
        legacy_hash = sha256(json.dumps(self.initial.points, sort_keys=True).encode("utf-8")).hexdigest()
        self.assertEqual(self.initial.take.signature, legacy_hash)
        self.assertNotIn("strokes", self.initial.record())
        self.assertTrue(self.initial.matches(0, 3))
        isolated = self.initial.begin_region().with_stroke(2, [(28, 13)], 7, False, "brush")
        self.assertTrue(isolated.adding_region)
        self.assertFalse(isolated.can_render(1, 3))
        isolated = isolated.with_stroke(2, [(29, 13), (31, 16)], 0, True, "stroke")
        self.assertEqual(isolated.prompt_frames(0, 3), (2,))
        self.assertFalse(isolated.prompt_points)
        self.assertTrue(isolated.can_render(1, 3))
        self.assertTrue(isolated.matches(0, 3))
        self.assertEqual(isolated.cancel_region(), self.initial)
        save_mattes(self.shot, [isolated])
        self.assertEqual(load_mattes(self.shot), [isolated])
        self.assertFalse(isolated.without_prompts(2).has_prompts(2))
        self.assertTrue(isolated.without_prompts(2).matches(0, 3))

    def test_preview_and_append_preserve_original_bytes_and_rgb_patches(self):
        old_file = matte_path(self.root, self.initial, 2)
        original_bytes = old_file.read_bytes()
        patch_id = "b" * 32
        prior_patch = self.root / self.initial.id / "trimap-patches" / f"{patch_id}.png"
        prior_patch.parent.mkdir()
        correction = self.baseline.copy()
        correction[12, 10] = 22000
        write_alpha(prior_patch, correction)
        edit = ObjectEdits(strokes={2: (BrushStroke("unknown", 2, ((10, 12),)),)},
                           patches={2: RefinedPatch(patch_id, self.initial.take.id)})
        save_edits(self.root, {self.initial.id: edit})

        addition = np.zeros_like(self.baseline)
        addition[10:17, 25:34] = 48000
        pending = self.initial.begin_region().with_stroke(2, [(27, 11), (30, 14)], 5, True, "brush")
        save_mattes(self.shot, [pending])
        manifest_records = []

        def worker(_command, work, *_):
            manifest = json.loads((work / "matte.json").read_text(encoding="utf-8"))
            manifest_records.append(manifest)
            output = work / "alpha"
            output.mkdir()
            first, last = manifest["output_range"]
            for index in range(first, last + 1):
                write_alpha(output / f"{manifest['first'] + index:06d}.png", addition)

        with patch("camtrack.matte.matte_runtime", return_value=("python", "model")), \
                patch("camtrack.matte._run_process", side_effect=worker):
            preview = render_matte(self.shot, pending, (2, 2), preview=True)
            self.assertEqual(load_mattes(self.shot), [pending])
            rendered = render_matte(self.shot, pending, (1, 2))

        expected = np.maximum(self.baseline, addition)
        self.assertEqual(len(manifest_records[1]["regions"]), 1)
        self.assertEqual(manifest_records[1]["regions"][0]["strokes"]["1"][0]["mode"], "brush")
        self.assertEqual(manifest_records[1]["regions"][0]["points"], {})
        np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(preview, dtype=np.uint8), cv2.IMREAD_UNCHANGED), expected)
        np.testing.assert_array_equal(read_alpha(matte_path(self.root, rendered, 2)), expected)
        self.assertEqual(old_file.read_bytes(), original_bytes)
        self.assertEqual(matte_path(self.root, rendered, 3).read_bytes(), old_file.read_bytes())
        self.assertNotEqual(rendered.take.id, self.initial.take.id)
        self.assertTrue(rendered.matches(0, 3))
        self.assertFalse(rendered.adding_region)
        self.assertEqual((rendered.regions[0].first, rendered.regions[0].last), (1, 2))
        save_mattes(self.shot, [rendered])
        self.assertEqual(load_mattes(self.shot), [rendered])

        edits = load_edits(self.root)
        self.assertEqual(edits, {self.initial.id: edit})
        processor = MatteProcessor(self.root, {}, [rendered], edits)
        self.assertEqual(processor.render(rendered, 2)[12, 10], 22000)
        self.assertEqual(processor.render(rendered, 2)[12, 28], 48000)
        self.assertEqual(processor.render(rendered, 2, original=True)[12, 10], 36000)

    def test_cancellation_keeps_the_old_take_and_pending_prompts(self):
        pending = self.initial.begin_region().with_point(1, 30, 12, True)
        save_mattes(self.shot, [pending])
        cancel = Event()

        def worker(_command, work, *_):
            output = work / "alpha"
            output.mkdir()
            for index in range(4):
                write_alpha(output / f"{index:06d}.png", self.baseline)
            cancel.set()

        with patch("camtrack.matte.matte_runtime", return_value=("python", "model")), \
                patch("camtrack.matte._run_process", side_effect=worker):
            with self.assertRaises(InterruptedError):
                render_matte(self.shot, pending, (0, 3), cancel=cancel)
        self.assertEqual(load_mattes(self.shot), [pending])
        self.assertEqual([folder.name for folder in (self.root / pending.id).iterdir()], [pending.take.id])


if __name__ == "__main__":
    unittest.main()
