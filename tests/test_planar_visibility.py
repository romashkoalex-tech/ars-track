"""A planar track preserves full corners at the edge and reacquires the same visible plane."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from camtrack.graph_frames import plate_stream
from camtrack.graph_runtime import GraphRunner
from camtrack.graph_types import Clip, Context
from camtrack.node_graph import Graph, Link, Node
from camtrack.nodes.planar_tracker import picked_corners
from camtrack.planar_tracking import track_quad
from camtrack.project import ShotProject
from test_image_nodes import write_rgb


FRAME_SIZE = (352, 228)
BOARD_SIZE = (148, 114)
BOARD_TOP = 54
BACKGROUND = (30, 41, 59)
LEFT_POSITIONS = (24, 11, -2, -15, -29, -45, -60, -75, -91, -108, -126, -148,
                  -163, -167, -151, -123, -104, -84, -62, -45, -27, -11, 5, 23)
DECOY_FRAME = 12
FRAME_SCALE = np.float32(FRAME_SIZE) - 1.


def _texture(seed):
    rng = np.random.default_rng(seed)
    gray = cv2.resize(rng.integers(25, 231, (24, 31), dtype=np.uint8), BOARD_SIZE,
                      interpolation=cv2.INTER_LINEAR)
    for _ in range(20):
        point = int(rng.integers(7, BOARD_SIZE[0] - 7)), int(rng.integers(7, BOARD_SIZE[1] - 7))
        cv2.circle(gray, point, int(rng.integers(2, 8)), int(rng.integers(20, 236)), 1, cv2.LINE_AA)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _place(frame, board, left, top):
    right = min(frame.shape[1], left + board.shape[1])
    start = max(0, left)
    if start < right:
        frame[top:top + board.shape[0], start:right] = board[:, start - left:right - left]


def _shot(root, *, right_edge=False):
    width, height = FRAME_SIZE
    board_width, board_height = BOARD_SIZE
    positions = [width - board_width - left if right_edge else left for left in LEFT_POSITIONS]
    footage = [{"index": i, "file_name": f"{i:06}.png", "time_seconds": i / 24}
               for i in range(len(positions))]
    project = ShotProject(root, {"version": 1, "title": "Planar edge fixture", "fps": "24",
                                 "image_size": list(FRAME_SIZE), "frames": footage})
    project.frames_dir.mkdir(parents=True)
    target, decoy = _texture(891), _texture(207)
    images, expected = [], []
    for index, left in enumerate(positions):
        frame = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
        _place(frame, target, left, BOARD_TOP)
        if index == DECOY_FRAME:
            other = width - board_width - 12 if right_edge else 12
            _place(frame, decoy, other, BOARD_TOP + 2)
        write_rgb(project.frame_path(index), frame)
        images.append(frame)
        right, bottom = left + board_width - 1, BOARD_TOP + board_height - 1
        expected.append(np.float32(((left, BOARD_TOP), (right, BOARD_TOP), (right, bottom), (left, bottom))))
    return project, images, expected


class PlanarVisibilityTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def test_tracks_through_partial_exits_and_reacquires_forward_and_backward(self):
        for right_edge in (False, True):
            with self.subTest(right_edge=right_edge):
                project, _, expected = _shot(self.base / ("right" if right_edge else "left"), right_edge=right_edge)
                source = plate_stream(Clip(project))
                reference = len(expected) - 1 if right_edge else 0
                quads = track_quad(source, 0, len(expected) - 1, reference, expected[reference] / FRAME_SCALE,
                                   max_side=max(FRAME_SIZE))

                absent = {str(index) for index, left in enumerate(LEFT_POSITIONS) if left <= -BOARD_SIZE[0]}
                clearly_visible = [str(index) for index, left in enumerate(LEFT_POSITIONS)
                                   if left >= -BOARD_SIZE[0] * .45]
                self.assertIn(str(DECOY_FRAME), absent)
                self.assertFalse(absent.intersection(quads), "Absent frames cannot publish a pose")
                self.assertEqual([index for index in clearly_visible if index not in quads], [],
                                 "The same textured plane should be reacquired")
                for index in clearly_visible:
                    pixels = np.asarray(quads[index]) * FRAME_SCALE
                    np.testing.assert_allclose(pixels, expected[int(index)], rtol=0, atol=4, err_msg=f"Frame {index}")

                at_edge = np.asarray(quads["6"])
                if right_edge:
                    self.assertGreater(at_edge[1, 0], 1.12)
                else:
                    self.assertLess(at_edge[0, 0], -.12)

    def test_warp_clips_without_squeezing_and_no_insert_appears_during_the_gap(self):
        project, images, expected = _shot(self.base / "clip")
        left_color, right_color = ((228, 29, 53), (24, 181, 96))
        texture = np.empty((64, 96, 3), dtype=np.uint8)
        texture[:, :43] = left_color
        texture[:, 43:] = right_color
        insert = self.base / "insert.png"
        write_rgb(insert, texture)

        nodes = (Node("shot", "footage", 0, 0), Node("insert", "media_file", 0, 0, {"path": str(insert)}),
                 Node("tracking", "planar_tracker", 0, 0, picked_corners(expected[0] / FRAME_SCALE * 100, 1)))
        graph = Graph(nodes, (Link("shot", "image", "tracking", "image"), Link("insert", "image", "tracking", "insert")))
        runner = GraphRunner(Context(project, graph, execute=True))
        rendered = plate_stream(runner.evaluate("tracking", "image"))
        tracks = runner.evaluate("tracking", "tracks").tracks

        partial, gone, last = 6, DECOY_FRAME, len(images) - 1
        row = BOARD_TOP + BOARD_SIZE[1] // 2
        pixels = rendered.sample(partial).pixels
        # At x=16 the original plane was already past the texture split. Clamping the left corner to
        # the frame would incorrectly compress the entire image and place the left color here.
        np.testing.assert_allclose(pixels[row, 16], right_color, rtol=0, atol=1)
        np.testing.assert_array_equal(pixels[row, 230], images[partial][row, 230])
        self.assertLess(tracks[0].samples[partial].x, -50)

        np.testing.assert_array_equal(rendered.sample(gone).pixels, images[gone])
        np.testing.assert_array_equal(rendered.sample(gone + 1).pixels, images[gone + 1])
        self.assertTrue(all(gone not in track.samples and gone + 1 not in track.samples for track in tracks))

        pixels = rendered.sample(last).pixels
        np.testing.assert_allclose(pixels[row, LEFT_POSITIONS[last] + 25], left_color, rtol=0, atol=1)
        np.testing.assert_allclose(pixels[row, LEFT_POSITIONS[last] + 125], right_color, rtol=0, atol=1)
        self.assertTrue(all(last in track.samples for track in tracks))
