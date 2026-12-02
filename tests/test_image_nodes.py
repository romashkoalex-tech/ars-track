"""Check lazy RGB node outputs through the ordinary graph and sequence export."""

from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack.graph_frames import plate_stream
from camtrack.graph_runtime import GraphRunner
from camtrack.graph_shot import _stamp
from camtrack.graph_types import Context
from camtrack.image_streams import clip_revision
from camtrack.local_tools import find_ffmpeg, find_ffprobe
from camtrack.node_graph import Graph, Link, Node
from camtrack.project import ShotProject, capture, write_json


def write_rgb(path, rgb):
    encoded, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not encoded:
        raise RuntimeError("Could not prepare test image")
    data.tofile(path)


class ImageNodesTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        rate = Fraction(24)
        frames = [{"index": i, "file_name": f"{i:06}.png", "time_seconds": float(i / rate),
                   "source_frame": i, "source_time_seconds": float(i / rate)} for i in range(6)]
        self.width, self.height = 320, 220
        self.project = ShotProject(self.root / "shot", {
            "version": 1, "title": "Image nodes", "fps": "24/1",
            "image_size": [self.width, self.height], "frames": frames,
        })
        self.project.frames_dir.mkdir(parents=True)
        rng = np.random.default_rng(7)
        self.texture = rng.integers(10, 235, (self.height, self.width, 3), dtype=np.uint8)
        self.texture = cv2.GaussianBlur(self.texture, (3, 3), .5)
        self.corners = np.float32(((0, 0), (self.width - 1, 0),
                                  (self.width - 1, self.height - 1), (0, self.height - 1)))
        self.motion = []
        for index in range(len(frames)):
            moving = self.corners + index * np.float32(((2.9, 1.5), (2.1, -.25), (1.5, 1.1), (3.2, 2.)))
            matrix = cv2.getPerspectiveTransform(self.corners, moving)
            self.motion.append(matrix)
            image = cv2.warpPerspective(self.texture, matrix, (self.width, self.height), borderMode=cv2.BORDER_REFLECT)
            write_rgb(self.project.frame_path(index), image)

    def runner(self, graph, **kwargs):
        return GraphRunner(Context(self.project, graph, **kwargs))

    def test_crop_resize_and_export_keep_timing(self):
        nodes = (Node("src", "footage", 0, 0),
                 Node("crop", "crop", 0, 0, {"x": 20, "y": 30, "width": 80, "height": 50}),
                 Node("size", "resize", 0, 0, {"width": 160, "filter": "nearest"}),
                 Node("trim", "clip_range", 0, 0, {"first": 2, "last": 4}),
                 Node("export", "export_plates", 0, 0))
        graph = Graph(nodes, tuple(Link(nodes[i].id, "image", nodes[i + 1].id, "image") for i in range(4)))
        runner = self.runner(graph)
        crop = plate_stream(runner.evaluate("crop")).sample(0).pixels
        np.testing.assert_array_equal(crop, self.texture[30:80, 20:100])
        result = runner.evaluate("trim")
        self.assertEqual((result.project.image_size, result.project.tracking_range, result.project.fps),
                         ((160, 100), (1, 3), "24/1"))
        self.assertEqual(result.project.frames, self.project.frames)
        stream = plate_stream(result)
        self.assertEqual(stream.sample(2, max_side=64).pixels.shape, (40, 64, 3))
        with self.assertRaises(ValueError):
            stream.sample(0)

        destination = self.root / "out"
        self.assertEqual(self.runner(graph, execute=True, destination=destination).evaluate("export"), destination)
        manifest = json.loads((destination / "plates.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest["resolution"], manifest["plate_range"], manifest["fps"]),
                         ([160, 100], [1, 3], "24/1"))
        self.assertEqual(manifest["space"], "processed")
        frame = cv2.imdecode(np.fromfile(destination / "000002.png", dtype=np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), stream.sample(2).pixels)

    def test_checkerboard_and_still_follow_the_active_timeline(self):
        still = self.root / "изображение.png"
        pixels = np.full((19, 31, 3), (240, 30, 14), dtype=np.uint8)
        write_rgb(still, pixels)
        nodes = (Node("board", "checkerboard", 0, 0, {"width": 200, "height": 120, "tile": 20, "animate": True}),
                 Node("still", "media_file", 0, 0, {"path": str(still)}))
        graph = Graph(nodes)
        runner = self.runner(graph)
        board = plate_stream(runner.evaluate("board"))
        self.assertEqual(board.clip.project.tracking_range, (0, 5))
        first = board.sample(0).pixels
        self.assertEqual(first[0, 0, 0], 18)
        self.assertEqual(first[0, 20, 0], 235)
        self.assertGreater(np.abs(board.sample(5).pixels.astype(float) - first).mean(), 5.)
        image = plate_stream(runner.evaluate("still"))
        np.testing.assert_array_equal(image.sample(5).pixels, pixels)

        empty = ShotProject(self.root / "empty", {"version": 1, "title": "Empty", "fps": "24/1",
                                                   "image_size": [1, 1], "frames": []})
        result = GraphRunner(Context(empty, graph)).evaluate("still")
        self.assertEqual(result.project.tracking_range, (0, 0))
        np.testing.assert_array_equal(plate_stream(result).sample(0).pixels, pixels)

    def test_animated_checkerboard_is_a_trackable_source(self):
        graph = Graph((Node("board", "checkerboard", 0, 0, {"animate": True}),
                       Node("tracker", "planar_tracker", 0, 0)), (Link("board", "image", "tracker", "image"),))
        tracks = self.runner(graph, execute=True).evaluate("tracker", "tracks").tracks
        self.assertEqual(tuple(tracks[0].samples), tuple(range(6)))
        self.assertGreater(tracks[0].samples[5].x - tracks[0].samples[0].x, 5.)

    def test_planar_tracks_both_directions_and_reuses_geometry_for_insert(self):
        insert = self.root / "insert.png"
        write_rgb(insert, np.full((45, 70, 3), (242, 15, 22), dtype=np.uint8))
        target = np.float32(((60, 44), (245, 44), (245, 175), (60, 175)))
        reference = cv2.perspectiveTransform(target[None], self.motion[2])[0]
        ratios = reference / self.corners[2] * 100
        params = {"reference": 3}
        for name, (x, y) in zip(("top_left", "top_right", "bottom_right", "bottom_left"), ratios, strict=True):
            params[name + "_x"], params[name + "_y"] = float(x), float(y)
        graph = Graph((Node("plate", "footage", 0, 0), Node("still", "media_file", 0, 0, {"path": str(insert)}),
                       Node("track", "planar_tracker", 0, 0, params)),
                      (Link("plate", "image", "track", "image"), Link("still", "image", "track", "insert")))
        runner = self.runner(graph, execute=True)
        value = runner.evaluate("track", "tracks")
        self.assertEqual(len(value.tracks), 4)
        for index, motion in enumerate(self.motion):
            actual = [(track.samples[index].x, track.samples[index].y) for track in value.tracks]
            expected = cv2.perspectiveTransform(target[None], motion)[0] + .5
            np.testing.assert_allclose(actual, expected, atol=1.5)
        self.assertTrue(all(track.samples[2].manual for track in value.tracks))
        image = plate_stream(runner.evaluate("track", "image")).sample(3).pixels
        np.testing.assert_allclose(image[110, 150], [242, 15, 22], atol=1)
        with patch("camtrack.nodes.planar_tracker.track_quad", side_effect=AssertionError("Track cache ignored")):
            preview = self.runner(graph.edit("track", outline=False))
            self.assertEqual(len(preview.evaluate("track", "tracks").tracks[0].samples), 6)

        blank = np.zeros_like(self.texture)
        write_rgb(self.project.frame_path(5), blank)
        lost = self.runner(graph, execute=True)
        tracks = lost.evaluate("track", "tracks").tracks
        self.assertTrue(all(5 not in track.samples and 4 in track.samples for track in tracks))
        np.testing.assert_array_equal(plate_stream(lost.evaluate("track", "image")).sample(5).pixels, blank)

    def test_planar_still_produces_one_reference_and_checks_corner_order(self):
        image = self.root / "still.png"
        write_rgb(image, self.texture)
        graph = Graph((Node("src", "media_file", 0, 0, {"path": str(image)}),
                       Node("tracker", "planar_tracker", 0, 0)), (Link("src", "image", "tracker", "image"),))
        self.project.data["frames"] = []
        runner = self.runner(graph, execute=True)
        tracks = runner.evaluate("tracker", "tracks").tracks
        self.assertEqual([tuple(track.samples) for track in tracks], [(0,)] * 4)
        with self.assertRaises(ValueError):
            self.runner(graph.edit("tracker", top_left_x=99.), execute=True).evaluate("tracker")

    def test_planar_preview_reads_legacy_cache_but_run_refreshes_it(self):
        graph = Graph((Node("plate", "footage", 0, 0), Node("tracker", "planar_tracker", 0, 0)),
                      (Link("plate", "image", "tracker", "image"),))
        clip = self.runner(graph).evaluate("plate")
        corners = np.float32(((.2, .2), (.8, .2), (.8, .8), (.2, .8))).tolist()
        legacy = _stamp("planar-track-v1", clip_revision(clip), 0, corners, 960)
        cache = self.project.subdir("work") / "graph" / "tracker" / "cache"
        cache.mkdir(parents=True)
        previous = cache / (legacy + ".json")
        write_json(previous, {"range": [0, 5], "reference": 0, "quads": {"0": corners, "1": corners}})
        original = previous.read_bytes()

        with patch("camtrack.nodes.planar_tracker.track_quad", return_value={"0": corners}) as track:
            preview = self.runner(graph).evaluate("tracker", "tracks")
            self.assertEqual(set(preview.tracks[0].samples), {0, 1})
            track.assert_not_called()

            refreshed = self.runner(graph, execute=True).evaluate("tracker", "tracks")
            self.assertEqual(set(refreshed.tracks[0].samples), {0})
            track.assert_called_once()
            self.assertEqual(self.runner(graph).evaluate("tracker", "tracks"), refreshed)
            track.assert_called_once()
        self.assertEqual(previous.read_bytes(), original)

    def test_external_video_insert_uses_its_own_frame_rate(self):
        ffmpeg, ffprobe = find_ffmpeg(), find_ffprobe()
        if ffmpeg is None or ffprobe is None:
            self.skipTest("FFmpeg and FFprobe are required for an external video fixture")
        colors = ((225, 20, 20), (20, 225, 20), (20, 20, 225))
        for index, color in enumerate(colors):
            write_rgb(self.root / f"color-{index:02}.png", np.full((48, 64, 3), color, dtype=np.uint8))
        video = self.project.directory / "вставка.mkv"
        capture([str(ffmpeg), "-v", "error", "-framerate", "12", "-i", str(self.root / "color-%02d.png"),
                 "-c:v", "png", "-pix_fmt", "rgb24", str(video)])
        graph = Graph((Node("src", "footage", 0, 0), Node("video", "media_file", 0, 0, {"path": video.name}),
                       Node("tracker", "planar_tracker", 0, 0)),
                      (Link("src", "image", "tracker", "image"), Link("video", "image", "tracker", "insert")))
        runner = self.runner(graph, execute=True)
        self.assertEqual(Fraction(runner.evaluate("video").project.fps), 12)
        image = plate_stream(runner.evaluate("tracker", "image"))
        for index, color in enumerate((colors[0], colors[0], colors[1], colors[1], colors[2], colors[2])):
            np.testing.assert_allclose(image.sample(index).pixels[110, 150], color, atol=1)
        with patch("camtrack.nodes.media_file.import_video", side_effect=AssertionError("Video cache ignored")):
            cached = self.runner(graph, execute=True).evaluate("video")
            self.assertEqual(len(cached.project.frames), 3)
