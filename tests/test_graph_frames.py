"""Frame nodes must use their wires for source ranges, optics and cached takes."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack.alignment import SceneAlignment
from camtrack.depth import DepthScale
from camtrack.graph_frames import evaluate_frame, plate_stream
from camtrack.graph_types import Camera, Clip, Context, FrameStream
from camtrack.matte import MatteTake, ObjectMatte, load_mattes, matte_path, matte_root, save_mattes
from camtrack.matte_edit import AlphaSettings, ObjectEdits, read_alpha, save_edits, write_alpha
from camtrack.node_graph import Node, default_graph
from camtrack.node_render import MatteValue
from camtrack.project import ShotProject


class GraphFramesTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        frames = [dict(index=i, time_seconds=i / 24, file_name=f"{i:06d}.png") for i in range(4)]
        self.project = ShotProject(self.root, dict(fps="24", image_size=[32, 16], frames=frames))
        self.project.frames_dir.mkdir()
        self.alpha = np.zeros((16, 32), dtype=np.uint16)
        self.alpha[:, 15:] = 65535
        plate = np.repeat((self.alpha // 257).astype(np.uint8)[..., None], 3, axis=2)
        for index in range(len(frames)):
            cv2.imencode(".png", plate)[1].tofile(self.project.frame_path(index))
        self.clip = Clip(self.project)
        self.ctx = Context(self.project, default_graph())
        lens = dict(model="SIMPLE_RADIAL", width=32, height=16, params=[26., 16., 8., .4])
        self.camera = Camera(self.clip, {"cameras": {"1": lens}})
        self.corrected = Clip(self.project, self.camera)

    def _read(self, kind, *, params=None, **inputs):
        return evaluate_frame(self.ctx, Node(kind, kind, 0, 0, params or {}), inputs)

    def test_matte_and_shot_share_explicit_optics_and_refine_is_non_destructive(self):
        root = matte_root(self.project)
        obj = ObjectMatte.new("Bus").with_point(0, 20, 8, True)
        obj = replace(obj, take=MatteTake("a" * 32, 0, 3, obj.signature(0, 3), False))
        save_mattes(self.project, [obj])
        path = matte_path(root, obj, 0)
        path.parent.mkdir(parents=True)
        write_alpha(path, self.alpha)
        save_edits(root, {obj.id: ObjectEdits(AlphaSettings(shift=3.))})

        matte = Node("matte", "matte", 0, 0, {"source": "project"})
        source = evaluate_frame(self.ctx, matte, {"image": self.corrected})
        raw = source.sample(0).pixels
        plate = plate_stream(self.corrected).sample(0).pixels[:, :, 0]
        np.testing.assert_allclose(plate / 255., raw, atol=1.5 / 255.)
        refined = self._read("refine", alpha=source)
        self.assertGreater(refined.sample(0).pixels.sum(), raw.sum())
        self.assertNotEqual(source.fingerprint, refined.fingerprint)
        np.testing.assert_array_equal(read_alpha(path), self.alpha)

    def test_depth_only_executes_for_wired_range_and_camera_controls_units(self):
        trimmed = ShotProject(self.root, {**self.project.data, "tracking_range": [1, 2]})
        clip = Clip(trimmed, self.camera)
        depth = Node("depth", "depth", 0, 0)
        calls = []

        def fake_infer(work, frames_dir, frames, *args):
            work.mkdir()
            calls.append((frames_dir, [row["plate_index"] for row in frames]))
            fields = np.ones((2, 16, 32), dtype=np.float32)
            fields[:, :, 26:] = np.nan
            np.save(work / "disparities.npy", fields)
            return fields, {"device": "fixture"}

        def scene_scale(fields, frames, points, size, metric, factor):
            return DepthScale(1., 0., .1, 20., "meters") if metric and factor == .01 else None

        with patch("camtrack.node_render._infer", fake_infer), patch("camtrack.node_render._scene_scale", scene_scale):
            waiting = evaluate_frame(self.ctx, depth, {"image": clip})
            self.assertIsNone(waiting.depth_status)
            self.assertFalse(calls)
            with self.assertRaises(ValueError):
                waiting.sample(1)
            relative = evaluate_frame(replace(self.ctx, execute=True), depth, {"image": clip})
            self.assertEqual(calls, [(self.project.frames_dir, [1, 2])])
            self.assertEqual(relative.depth_status.units, "relative")
            self.assertEqual((relative.depth_status.first, relative.depth_status.last), (1, 2))
            value = relative.sample(1, max_side=16)
            self.assertEqual(value.pixels.shape, (8, 16))
            self.assertTrue(np.any(~value.coverage))
            self.assertTrue(np.all(value.pixels[~value.coverage] == 0))
            alignment = SceneAlignment(np.zeros(3), np.eye(3), .01, "cm", {}, 1., None)
            aligned_camera = replace(self.camera, alignment=alignment)
            metric = evaluate_frame(self.ctx, depth, {"image": clip, "camera": aligned_camera})
            self.assertEqual(metric.depth_status.units, "meters")
            self.assertNotEqual(metric.fingerprint, relative.fingerprint)
            via_clip = evaluate_frame(self.ctx, depth, {"image": Clip(trimmed, aligned_camera)})
            self.assertEqual(via_clip.fingerprint, metric.fingerprint)
            self.assertEqual(len(calls), 1)
            with self.assertRaises(ValueError):
                metric.sample(0)
            mask_stream = self._read("z_range", z=metric)
            self.assertEqual(mask_stream.depth_status, metric.depth_status)
            mask = mask_stream.sample(1, max_side=16)
            np.testing.assert_array_equal(mask.pixels, value.coverage.astype(np.float32))

    def test_composite_math_and_rejects_alternative_ranges_and_lenses(self):
        def stream(clip, value):
            return FrameStream("matte", clip, lambda index, **kwargs: MatteValue(np.full((2, 4), value, np.float32)),
                               fingerprint=str(value))

        a, b = stream(self.clip, .8), stream(self.clip, .25)
        for mode, expected in (("intersect", .2), ("union", .8), ("subtract", .6)):
            output = self._read("combine_mattes", params={"operation": mode}, a=a, b=b)
            self.assertAlmostEqual(float(output.sample(0).pixels[0, 0]), expected)
            old_key = json.dumps([mode, {}, [a.fingerprint, b.fingerprint]], sort_keys=True).encode()
            self.assertEqual(output.fingerprint, sha256(old_key).hexdigest())
        self.assertAlmostEqual(float(self._read("invert_matte", alpha=a).sample(0).pixels[0, 0]), .2)
        with self.assertRaises(ValueError):
            self._read("combine_mattes", a=a, b=stream(self.corrected, .2))
        trimmed = Clip(ShotProject(self.root, {**self.project.data, "tracking_range": [1, 2]}))
        with self.assertRaises(ValueError):
            self._read("combine_mattes", a=a, b=stream(trimmed, .2))

    def test_node_scoped_matte_recomputes_if_sam_configuration_changes(self):
        owner = ShotProject(self.root / "node", self.project.data.copy())
        obj = ObjectMatte.new("Local bus").with_point(0, 24, 8, True)
        save_mattes(owner, [obj])
        renders = []

        def fake_sam(project, source, bounds, *, refine, edge_width, **kwargs):
            self.assertIs(project, owner)
            renders.append((refine, edge_width))
            start, stop = bounds
            take = MatteTake(f"{len(renders):032x}", start, stop, source.signature(start, stop), refine)
            result = replace(source, take=take)
            for index in range(start, stop + 1):
                path = matte_path(matte_root(project), result, index)
                path.parent.mkdir(exist_ok=True, parents=True)
                write_alpha(path, self.alpha)
            return result

        inputs = {"image": self.clip}
        raw = Node("matte", "matte", 0, 0)
        rgb = replace(raw, params={**raw.params, "refine": True, "edge_width": 9})
        with patch("camtrack.nodes.matte.matte_project", return_value=owner), patch("camtrack.nodes.matte.render_matte", fake_sam):
            with self.assertRaises(ValueError):
                evaluate_frame(self.ctx, raw, inputs).sample(0)
            execute = replace(self.ctx, execute=True)
            a = evaluate_frame(execute, raw, inputs)
            self.assertEqual(evaluate_frame(execute, raw, inputs).fingerprint, a.fingerprint)
            b = evaluate_frame(execute, rgb, inputs)
            self.assertNotEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(renders, [(False, 0), (True, 9)])
        self.assertEqual(load_mattes(self.project), [])
        self.assertEqual(load_mattes(owner)[0].take.id, f"{2:032x}")
