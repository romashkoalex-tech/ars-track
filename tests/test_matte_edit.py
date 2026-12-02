"""Verify matte edits preserve takes and reject unsupported temporal corrections."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from camtrack.local_tools import ROOT
from camtrack.matte import MatteTake, ObjectMatte, matte_path
from camtrack.matte_edit import (
    AlphaSettings, BrushStroke, MatteProcessor, ObjectEdits,
    load_edits, run_trimap_refine, save_edits, write_alpha,
)


def make_take(root, name, frames):
    obj = ObjectMatte.new(name)
    take = MatteTake("a" * 32, 0, len(frames) - 1, obj.signature(0, len(frames) - 1), False)
    obj = replace(obj, take=take)
    for index, alpha in enumerate(frames):
        target = matte_path(root, obj, index)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_alpha(target, alpha)
    return obj


def save_image(path, image):
    cv2.imencode(".png", image)[1].tofile(path)
    return path


class MatteEditTest(unittest.TestCase):
    def test_settings_and_strokes_round_trip_without_changing_take(self):
        base = np.zeros((32, 64), dtype=np.uint16)
        base[:, 24:] = 65535
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            obj = make_take(root, "主 – фута́ж", [base, base])
            edit = ObjectEdits().with_settings(AlphaSettings(shift=.5))
            edit = edit.with_settings(AlphaSettings(shift=-1), index=1)
            edit = edit.with_stroke(1, BrushStroke("foreground", 2, ((5, 5),)))
            save_edits(root, {obj.id: edit})
            edits = load_edits(root)
            self.assertEqual(edits, {obj.id: edit})
            processor = MatteProcessor(root, {}, [obj], edits)
            self.assertEqual(processor.render(obj, 0)[15, 23], 32768)
            self.assertEqual(processor.render(obj, 1)[15, 24], 0)
            self.assertEqual(processor.render(obj, 1)[5, 5], 65535)
            self.assertEqual(processor.render(obj, 0, max_side=32).shape, (16, 32))
            np.testing.assert_array_equal(processor.render(obj, 1, original=True), base)
            self.assertEqual(edit.reset_settings(1).settings(1).shift, .5)
            smoother = {obj.id: edit.with_settings(AlphaSettings(feather=4, black=.1, white=.9))}
            feathered = MatteProcessor(root, {}, [obj], smoother).render(obj, 0)
            self.assertEqual(feathered[15, 9], 0)
            self.assertTrue(0 < feathered[15, 23] < 32768)
            self.assertTrue(32768 < feathered[15, 24] < 65535)
            self.assertEqual(feathered[15, 40], 65535)

    def test_holdout_reads_excluded_raw_take_without_recursing(self):
        base = np.full((32, 48), 65535, dtype=np.uint16)
        excluded = np.zeros_like(base)
        excluded[8:24, 8:40] = 32768
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            obj = make_take(root, "Object", [base])
            holdout = make_take(root, "Holdout", [excluded])
            edits = {obj.id: ObjectEdits(AlphaSettings(holdout=holdout.id)),
                     holdout.id: ObjectEdits(AlphaSettings(white=.5, holdout=obj.id))}
            processor = MatteProcessor(root, {}, [obj, holdout], edits)
            rendered = processor.render(obj, 0)
            self.assertEqual(rendered[12, 12], 32767)
            self.assertEqual(rendered[4, 4], 65535)

    def test_temporal_correction_requires_motion_support_and_neighbor_agreement(self):
        height, width = 80, 128
        rng = np.random.default_rng(13)
        texture = rng.integers(20, 235, size=(height, width), dtype=np.uint8)
        texture = cv2.GaussianBlur(texture, (5, 5), .8)
        truth = np.zeros((height, width), dtype=np.uint16)
        truth[:, 64:] = 65535
        raw_center = np.zeros_like(truth)
        raw_center[:, 66:] = 65535
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            obj = make_take(root, "Object", [np.roll(truth, -3, axis=1), raw_center, np.roll(truth, 3, axis=1)])
            edits = {obj.id: ObjectEdits(AlphaSettings(chatter=1))}
            paths = {i: save_image(root / f"{i}.png", np.roll(texture, shift, axis=1))
                     for i, shift in enumerate((-3, 0, 3))}
            corrected = MatteProcessor(root, paths, [obj], edits).render(obj, 1)
            raw_error = np.abs(raw_center.astype(float) - truth)[10:-10, 58:70].mean()
            corrected_error = np.abs(corrected.astype(float) - truth)[10:-10, 58:70].mean()
            self.assertLess(corrected_error, .3 * raw_error)
            for path in paths.values():
                save_image(path, np.full_like(texture, 90))
            flat = MatteProcessor(root, paths, [obj], edits).render(obj, 1)
            np.testing.assert_array_equal(flat, raw_center)

    def test_refinement_is_local_and_bound_to_the_source_take(self):
        python = ROOT / ".runtime" / "passes-venv" / "Scripts" / "python.exe"
        if not python.is_file():
            self.skipTest("Source checkout has no optional PyMatting runtime.")
        width = 96
        ramp = np.clip((np.arange(width) - 42) / 12, 0, 1)
        plate = np.rint(np.tile((ramp[:, None] * (190, 215, 220)
                                + (1 - ramp[:, None]) * (35, 20, 50)), (64, 1, 1))).astype(np.uint8)
        base = np.zeros((64, width), dtype=np.uint16)
        base[:, 48:] = 65535
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            obj = make_take(root, "Soft edge", [base])
            plate_path = save_image(root / "футаж.png", plate)
            edit = ObjectEdits().with_stroke(0, BrushStroke("unknown", 11, ((48, 17), (48, 47))))
            refined = run_trimap_refine(root, obj, 0, plate_path, edit, python)
            processor = MatteProcessor(root, {0: plate_path}, [obj], {obj.id: refined})
            result = processor.render(obj, 0)
            self.assertGreater(result[32, 48], 10000)
            self.assertLess(result[32, 48], 55500)
            np.testing.assert_array_equal(result[:4], base[:4])
            newer = replace(obj, take=replace(obj.take, id="b" * 32))
            newer_path = matte_path(root, newer, 0)
            newer_path.parent.mkdir()
            write_alpha(newer_path, base)
            np.testing.assert_array_equal(processor.render(newer, 0), base)
            self.assertFalse(refined.clear_strokes(0).patches)
