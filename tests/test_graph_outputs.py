"""Graph output nodes publish full-resolution data from the connected branch."""

import csv
import json
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import OpenEXR

from camtrack.alignment import SceneAlignment
from camtrack.graph_outputs import evaluate_output
from camtrack.graph_types import Camera, Clip, Context, FrameStream, Splats, Tracks
from camtrack.matte_edit import read_alpha
from camtrack.node_graph import Graph, Node
from camtrack.node_render import DepthValue, MatteValue
from camtrack.nodes import export_plates
from camtrack.point_tracks import PointTrack, Sample
from camtrack.project import ShotProject
from camtrack.rgb_png_worker import find_worker
from camtrack.scene_cubes import SceneCube


class GraphOutputsTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        project = ShotProject(self.root / "shot", {
            "version": 1, "title": "Short shot", "fps": "24000/1001", "image_size": [12, 8],
            "tracking_range": [1, 3],
            "frames": [dict(index=i, time_seconds=i * 1001 / 24000, file_name=f"{i:06d}.png", source_frame=i * 2)
                       for i in range(5)],
        })
        project.frames_dir.mkdir(parents=True)
        for i in range(5):
            bgr = np.full((8, 12, 3), (11 + i, 29, 61), dtype=np.uint8)
            cv2.imencode(".png", bgr)[1].tofile(project.frame_path(i))
        self.clip = Clip(project)

    def sink(self, kind, inputs, *, destination=None, cancel=None, progress=None, execute=True, **params):
        node = Node("out", kind, 0, 0, params)
        context = Context(self.clip.project, Graph((node,)), execute=execute, cancel=cancel, progress=progress,
                          destination=destination or self.root / kind)
        return evaluate_output(context, node, inputs)

    def camera(self):
        frames = [dict(frame, camera_id=1, world_from_camera=np.eye(4).tolist())
                  for frame in self.clip.project.tracking_frames()]
        solution = {"image_size": [12, 8], "frames": frames, "tracking_range": [1, 3],
                    "cameras": {"1": dict(model="PINHOLE", width=12, height=8, params=[10, 10, 6, 4])},
                    "points": [dict(id=1, xyz=[3, 4, 5], rgb=[21, 36, 125])]}
        alignment = SceneAlignment(np.ones(3), np.eye(3), .5, "m", {}, 1., None)
        cube = SceneCube(1, (3, 4, 5), (1, 1, 1))
        return Camera(self.clip, solution, alignment, (cube,))

    def test_png_and_exr_use_branch_range_and_preserve_precision(self):
        def matte(index, *, max_side, cancel):
            self.assertIsNone(max_side)
            return MatteValue(np.full((8, 12), index * 12345 / 65535., dtype=np.float32))

        matte_folder = self.sink("png", {"alpha": FrameStream("matte", self.clip, matte)})
        self.assertEqual(sorted(file.name for file in matte_folder.glob("*.png")),
                         ["000001.png", "000002.png", "000003.png"])
        alpha = read_alpha(matte_folder / "000003.png")
        self.assertEqual(alpha.shape, (8, 12))
        np.testing.assert_array_equal(alpha, np.full_like(alpha, 37035))
        matte_info = json.loads((matte_folder / "matte.json").read_bytes())
        self.assertEqual((matte_info["plate_range"], matte_info["space"]), ([1, 3], "original"))

        coverage = np.indices((8, 12)).sum(axis=0) % 2 == 0

        def depth(index, *, max_side, cancel):
            self.assertIsNone(max_side)
            return DepthValue(np.full((8, 12), index + .314159, dtype=np.float32), coverage, "meters", (1., 4.))

        depth_folder = self.sink("exr_depth", {"z": FrameStream("depth", self.clip, depth)})
        with OpenEXR.File(str(depth_folder / "000002.exr"), separate_channels=True) as image:
            self.assertEqual(set(image.channels()), {"Z", "coverage"})
            z = image.channels()["Z"].pixels
            self.assertEqual(z.dtype, np.float32)
            np.testing.assert_array_equal(z, np.where(coverage, np.float32(2.314159), 0))
            np.testing.assert_array_equal(image.channels()["coverage"].pixels, coverage)
        depth_info = json.loads((depth_folder / "depth.json").read_bytes())
        self.assertEqual((depth_info["plate_range"], depth_info["units"]), ([1, 3], "meters"))

    def test_plates_write_original_or_connected_optics(self):
        original = self.sink("export_plates", {"image": self.clip})
        pixels = cv2.imdecode(np.fromfile(original / "000003.png", np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(pixels, np.full((8, 12, 3), (14, 29, 61), dtype=np.uint8))
        self.assertEqual(json.loads((original / "plates.json").read_bytes())["space"], "original")

        camera = self.camera()
        camera.solution["cameras"]["2"] = camera.solution["cameras"]["1"].copy()
        camera.solution["frames"][1].update(camera_id=None, world_from_camera=None)
        rectified_clip = Clip(self.clip.project, camera)
        prepared = self.sink("export_plates", {"image": rectified_clip}, destination=self.root / "rectified")
        metadata = json.loads((prepared / "plates.json").read_bytes())
        self.assertEqual((metadata["space"], metadata["original_plate_indices"]), ("mixed", [2]))

    @unittest.skipUnless(find_worker(), "Build the optional Rust RGB PNG worker")
    def test_native_rgb_png_preserves_pixels_and_manifest(self):
        project = self.clip.project
        renamed = project.frame_path(2).with_name("кадр 2.png")
        project.frame_path(2).rename(renamed)
        project.frames[2]["file_name"] = renamed.name
        inputs = {"image": self.clip}
        with patch("camtrack.rgb_png_worker.find_worker", return_value=None):
            legacy = self.sink("export_plates", inputs, destination=self.root / "legacy")
        progress = []
        with patch.object(export_plates, "_write_plate", side_effect=AssertionError("Expected native PNG encoding")):
            native = self.sink("export_plates", inputs, destination=self.root / "Экспорт RGB", progress=progress.append)
        self.assertEqual(len(progress), 2)
        self.assertEqual((native / "plates.json").read_bytes(), (legacy / "plates.json").read_bytes())
        self.assertEqual(sorted(file.name for file in native.glob("*.png")),
                         ["000001.png", "000002.png", "000003.png"])
        for path in native.glob("*.png"):
            actual = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
            expected = cv2.imdecode(np.fromfile(legacy / path.name, np.uint8), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(find_worker(), "Build the optional Rust RGB PNG worker")
    def test_native_rgb_png_fallback_and_cancellation_leave_no_partial_exports(self):
        project = self.clip.project
        inputs = {"image": self.clip}
        cancel = Event()
        destination = self.root / "cancelled"
        with self.assertRaises(InterruptedError):
            self.sink("export_plates", inputs, destination=destination, cancel=cancel,
                      progress=lambda _: cancel.set())
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".node-export-*")), [])
        plate = np.full((8, 12, 3), (1000, 8000, 63000), dtype=np.uint16)
        cv2.imencode(".png", plate)[1].tofile(project.frame_path(2))
        with patch.object(export_plates, "_write_plate", wraps=export_plates._write_plate) as fallback:
            result = self.sink("export_plates", inputs)
        self.assertEqual(fallback.call_count, 3)
        actual = cv2.imdecode(np.fromfile(result / "000002.png", np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(actual, (plate >> 8).astype(np.uint8))
        self.assertEqual(list(self.root.glob(".node-export-*")), [])

    def test_camera_and_stmap_exports_keep_alignment_and_plate_indices(self):
        camera = self.camera()
        camera_folder = self.sink("export_camera", {"camera": camera}, ae=True, undistort=True)
        metadata = json.loads((camera_folder / "camera.json").read_bytes())
        self.assertEqual((metadata["tracking_range"], metadata["fps"]), ([1, 3], "24000/1001"))
        self.assertEqual([frame["plate_index"] for frame in metadata["frames"]], [1, 2, 3])
        self.assertEqual(metadata["points"][0]["xyz"], [1., 1.5, 2.])
        self.assertEqual(metadata["axes"]["world_scale"], "meters")
        self.assertTrue((camera_folder / metadata["artifacts"]["obj"]).is_file())
        script = (camera_folder / "camera.jsx").read_text(encoding="utf-8-sig")
        shot = json.loads(re.search(r"var shot = (.+);", script).group(1))
        self.assertEqual(shot["startFrame"], 1)
        self.assertTrue((camera_folder / shot["plate"]).is_file())

        maps = self.sink("export_lens", {"camera": camera})
        for name in ("undistort", "redistort"):
            with OpenEXR.File(str(maps / "stmaps" / f"{name}.exr"), header_only=True) as image:
                start, end = image.header()["dataWindow"]
                np.testing.assert_array_equal(end - start + 1, [12, 8])

    def test_geometry_and_tracks_use_explicit_inputs(self):
        camera = self.camera()
        geometry = self.sink("export_geometry", {"camera": camera})
        self.assertTrue((geometry / "scene_objects.obj").is_file())
        metadata = json.loads((geometry / "geometry.json").read_bytes())
        self.assertEqual(metadata["cloud"]["source"], "tracking_points")
        ply = (geometry / "scene_points.ply").read_bytes().split(b"end_header\n", 1)[1]
        self.assertEqual(struct.unpack("<dddBBB", ply), (1., 1.5, 2., 21, 36, 125))

        source = self.root / "source.ply"
        source.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 0\nend_header\n")
        with patch("camtrack.nodes.export_geometry.export_cloud", side_effect=AssertionError("Unexpected conversion")):
            splats = self.sink("export_geometry", {"splats": Splats(source)}, destination=self.root / "gaussians")
        self.assertEqual((splats / "gaussian_scene.ply").read_bytes(), source.read_bytes())

        camera.solution["solve_token"] = "source-solve"
        trained = Splats(source, self.clip, {"source_solve_token": "source-solve", "backend": "gsplat",
                                             "rasterize_mode": "antialiased"})
        with patch("camtrack.nodes.export_geometry.export_cloud", return_value={"source": "gaussian_centers"}) as convert:
            combined = self.sink("export_geometry", {"camera": camera, "splats": trained}, destination=self.root / "combined")
        self.assertEqual(convert.call_args.kwargs["splats"], source)
        self.assertIs(convert.call_args.kwargs["alignment"], camera.alignment)
        self.assertEqual(json.loads((combined / "geometry.json").read_bytes())["splats"]["rasterize_mode"], "antialiased")

        track = PointTrack(1, "=Track", 10, {i: Sample(float(i), 2., i == 1) for i in range(5)})
        tracks = self.sink("export_tracks", {"tracks": Tracks(self.clip, (track,))})
        with (tracks / "tracks.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["project_index"] for row in rows], ["1", "2", "3"])
        self.assertEqual([row["source_frame_index"] for row in rows], ["2", "4", "6"])
        self.assertEqual(rows[0]["track_name"], "'=Track")

    def test_abort_keeps_destination_absent_and_never_replaces_it(self):
        cancel = Event()

        def read(index, *, max_side, cancel):
            if index == 2:
                cancel.set()
            return MatteValue(np.zeros((8, 12), dtype=np.float32))

        inputs = {"alpha": FrameStream("matte", self.clip, read)}
        with self.assertRaises(ValueError):
            self.sink("png", inputs, execute=False)
        with self.assertRaises(InterruptedError):
            self.sink("png", inputs, cancel=cancel)
        destination = self.root / "png"
        self.assertFalse(destination.exists())
        self.assertFalse(list(self.root.glob(".node-export-*")))
        destination.mkdir()
        existing = destination / "keep.txt"
        existing.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.sink("png", inputs)
        self.assertEqual(list(destination.iterdir()), [existing])
