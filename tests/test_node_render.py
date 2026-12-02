"""Read node outputs, preserve matte alignment, and publish cancellable PNG sequences."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack.matte import MatteTake, ObjectMatte, matte_path, matte_root
from camtrack.matte_edit import AlphaSettings, ObjectEdits, read_alpha, write_alpha
from camtrack.node_graph import default_graph
from camtrack.node_render import NodeRenderer
from camtrack.project import ShotProject


class NodeRenderTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.graph = default_graph()
        frames = [dict(index=i, time_seconds=i / 24, file_name=f"{i:06d}.png") for i in range(3)]
        self.project = ShotProject(self.root, dict(version=1, fps="24", frames=frames, image_size=[32, 16]))
        self.project.frames_dir.mkdir()
        obj = ObjectMatte.new("Test object").with_point(0, 17, 8, True)
        self.obj = replace(obj, take=MatteTake("e" * 32, 0, 2, obj.signature(0, 2), False))
        self.alpha = np.zeros((16, 32), dtype=np.uint16)
        self.alpha[:, 12:] = 65535
        self.alpha[5:10, 12] = 28784
        image = np.repeat((self.alpha // 257).astype(np.uint8)[..., None], 3, axis=2)
        for index, frame in enumerate(frames):
            encoded = cv2.imencode(".png", image)[1]
            encoded.tofile(self.project.frames_dir / frame["file_name"])
            path = matte_path(matte_root(self.project), self.obj, index)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_alpha(path, self.alpha)
        self.fields = np.empty((3, 16, 32), dtype=np.float32)
        self.fields[:, :, :12] = .75
        self.fields[:, :, 12:25] = 1.5
        self.fields[:, :, 25:] = np.nan

    def infer(self, work, *args):
        work.mkdir()
        np.save(work / "disparities.npy", self.fields)
        return self.fields, {"device": "fixture"}

    def renderer(self, solution=None, edits=None):
        return NodeRenderer(self.project, solution, objects=[self.obj], edits=edits or {})

    def test_z_range_uses_calibrated_values_and_retains_invalid_coverage(self):
        with patch("camtrack.node_render._infer", self.infer):
            status = self.renderer().build_depth()
        renderer = self.renderer()
        self.assertEqual(renderer.depth_status(), status)
        self.assertEqual(status.units, "relative")
        frame = renderer.frame(self.graph, 0)
        depth = frame.input("z_range", "z")
        self.assertEqual(depth.kind, "depth")
        self.assertEqual(depth.display().dtype, np.uint8)
        self.assertTrue(np.all(depth.display()[:, 25:] == 0))
        self.assertIs(depth, frame.render("depth"))
        np.testing.assert_array_equal(frame.render("z_range").pixels, depth.coverage.astype(np.float32))
        mask = self.graph.edit("z_range", near=.5, far=1.5, auto=False, softness=1.)
        matte = renderer.render(0, "z_range", graph=mask).pixels
        self.assertEqual(matte[0, 0], .5)
        self.assertEqual(matte[0, 13], 1.)
        self.assertEqual(matte[0, 30], 0.)
        inverted = renderer.render(0, "z_range", graph=mask.edit("z_range", invert=True)).pixels
        np.testing.assert_array_equal(inverted[depth.coverage], 1. - matte[depth.coverage])
        self.assertEqual(inverted[0, 30], 0.)

    def test_matte_and_footage_align_through_lens_and_edits_stay_non_destructive(self):
        lens = dict(model="SIMPLE_RADIAL", width=32, height=16, params=[26., 16., 8., .4])
        solution = {"cameras": {"1": lens}}
        renderer = self.renderer(solution, {self.obj.id: ObjectEdits(AlphaSettings(shift=4.))})
        frame = renderer.frame(self.graph, 0)
        self.assertEqual(frame.space, "undistorted")
        plate, matte = frame.plate().pixels, frame.render("matte").pixels
        np.testing.assert_allclose(plate[:, :, 0].astype(np.float32) / 255., matte, atol=1.5 / 255.)
        refined = frame.render("refine").pixels
        self.assertGreater(refined.sum(), matte.sum())
        antialias = self.graph.edit("refine", use_project_edits=False, shift=-1., feather=1.)
        tuned = renderer.render(0, "refine", graph=antialias, max_side=16).pixels
        self.assertEqual(tuned.shape, (8, 16))
        self.assertTrue(np.any((tuned > 0) & (tuned < 1)))
        np.testing.assert_array_equal(read_alpha(matte_path(matte_root(self.project), self.obj, 0)), self.alpha)

    def test_depth_cache_invalidation_and_no_partial_export(self):
        with patch("camtrack.node_render._infer", self.infer):
            renderer = self.renderer()
            renderer.build_depth()
        invalidated = ShotProject(self.root, {**self.project.data, "tracking_range": [1, 2]})
        self.assertIsNone(NodeRenderer(invalidated, objects=[self.obj]).depth_status())
        cancel = Event()
        cancelled = self.root / "cancelled"
        with self.assertRaises(InterruptedError):
            renderer.export_png(self.graph, "png", (0, 2), cancelled, progress=lambda _: cancel.set(), cancel=cancel)
        self.assertFalse(cancelled.exists())
        self.assertFalse(list(self.root.glob(".node-export-*")))
        png = renderer.export_png(self.graph, "png", (0, 0), self.root / "output")
        expected = self.alpha.copy()
        expected[:, 25:] = 0
        np.testing.assert_array_equal(read_alpha(png / "000000.png"), expected)
        metadata = json.loads((png / "matte.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["space"], "original")
        self.assertEqual(metadata["depth"]["units"], "relative")
        self.assertEqual(metadata["graph"], self.graph.as_dict())
        with self.assertRaises(FileExistsError):
            renderer.export_png(self.graph, "png", (0, 2), png)

    def test_legacy_frame_renderer_supports_all_combination_modes(self):
        renderer = self.renderer()
        graph = self.graph.connect("matte", "alpha", "intersect", "a").connect("matte", "alpha", "intersect", "b")
        a = renderer.render(0, "matte", graph=graph).pixels
        for mode, expected in (("union", a), ("subtract", a * (1. - a)), ("intersect", a * a)):
            changed = graph.edit("intersect", operation=mode)
            np.testing.assert_array_equal(renderer.render(0, "png", graph=changed).pixels, expected)


if __name__ == "__main__":
    unittest.main()
