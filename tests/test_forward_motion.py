import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from camtrack.initial_pair import _has_forward_parallax, forward_keyframes, write_registration_pairs


class ForwardMotionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.size = np.array([3840, 2160])
        self.camera = np.array([[2700., 0, 1920], [0, 2700., 1080], [0, 0, 1.]])
        self.xy = rng.uniform([420, 260], [3420, 1900], (1200, 2))
        self.depth = rng.uniform(3.5, 13, len(self.xy))
        self.xyz = np.column_stack(((self.xy - self.size / 2) / 2700, np.ones(len(self.xy)))) * self.depth[:, None]

    def project(self, translation, rotation=(0., 0., 0.)):
        xy, _ = cv2.projectPoints(self.xyz, np.asarray(rotation), np.asarray(translation),
                                  self.camera, None)
        return xy[:, 0]

    def test_forward_and_backward_moves_have_measurable_depth(self):
        for z in (-1., 1.):
            self.assertTrue(_has_forward_parallax(self.xy, self.project((0.04, 0.02, z)),
                                                  self.camera, self.size))

    def test_lateral_move_zoom_pan_and_single_plane_do_not_use_forward_seed(self):
        cases = [self.project((0.8, 0., 0.)), self.xy,
                 (self.xy - self.size / 2) * 1.12 + self.size / 2,
                 self.project((0., 0., 0.), rotation=(0.01, -0.04, 0.))]
        self.xyz *= (6 / self.depth)[:, None]
        cases.append(self.project((0.04, 0.02, -1.)))
        for second in cases:
            self.assertFalse(_has_forward_parallax(self.xy, second, self.camera, self.size))

    def test_registration_pairs_include_range_edges_and_follow_plate_order(self):
        names = [f"{i + 50:06d}.png" for i in range(247)]
        keys = forward_keyframes(names, [names[135], names[7]])
        self.assertIn(7, keys)
        self.assertIn(135, keys)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.txt"
            write_registration_pairs(path, names, keys)
            pairs = [line.split() for line in path.read_text().splitlines()]
        key_names = {names[i] for i in keys}
        for name in set(names) - key_names:
            targets = [key for frame, key in pairs if frame == name]
            self.assertEqual(len(set(targets)), 2)
            self.assertTrue(set(targets) <= key_names)
        self.assertEqual(len(pairs), 2 * (len(names) - len(keys)))
