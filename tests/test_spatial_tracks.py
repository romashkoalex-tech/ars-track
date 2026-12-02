import unittest

import numpy as np

from camtrack.point_tracks import PointTrack, Sample
from camtrack.project import with_observation_stats
from camtrack.solver import project_points
from camtrack.spatial_tracks import (
    fit_tracks, include_landmarks, landmark_observations, landmark_rows, refine_camera_with_tracks,
)


class SpatialTracksTest(unittest.TestCase):
    def setUp(self):
        camera = {"model": "SIMPLE_RADIAL", "width": 1920, "height": 1080,
                  "params": [1400., 960., 540., -.06]}
        rng = np.random.default_rng(42)
        xyz = rng.uniform((-2, -1.6, 5), (2, 1.6, 9), (75, 3))
        manual_xyz = np.array([[-1., -.7, 5.], [.25, .7, 6.], [1.4, -.45, 7.]])
        samples = [dict() for _ in manual_xyz]
        frames = []
        self.poor_index = 5
        for index in range(12):
            pose = np.eye(4)
            pose[:3, 3] = [index * .075, index * .017, index * .035]
            uv_manual, _ = project_points(camera, pose, manual_xyz)
            uv, _ = project_points(camera, pose, xyz)
            plate_index = 23 + index
            for track, (x, y) in zip(samples, uv_manual, strict=True):
                track[plate_index] = Sample(float(x), float(y), False)
            if index == self.poor_index:
                self.true_pose = pose.copy()
                pose[0, 3] += .007
            changed_uv, _ = project_points(camera, pose, xyz)
            rows = [[ident, float(x), float(y), float(e)] for ident, ((x, y), e) in enumerate(
                zip(uv, np.linalg.norm(changed_uv - uv, axis=1), strict=True), 1)]
            frames.append(dict(index=index, plate_index=plate_index, camera_id=1,
                               world_from_camera=pose.tolist(), observations=rows))
        self.xyz = manual_xyz
        points = [{"id": ident, "xyz": point.tolist()} for ident, point in enumerate(xyz, 1)]
        self.solution = with_observation_stats(dict(cameras={"1": camera}, points=points), frames)
        self.tracks = [PointTrack(i, f"Mark {i}", 16, track, True) for i, track in enumerate(samples, 1)]

    def test_fit_rejects_outliers_and_uses_the_plate_index(self):
        track = self.tracks[0]
        corrupted = dict(track.samples)
        for index in (25, 32):
            sample = corrupted[index]
            corrupted[index] = Sample(sample.x + 70, sample.y - 45, False)
        edited = PointTrack(track.id, track.name, track.radius, corrupted, True)
        fits = fit_tracks(self.solution, [edited])
        self.assertEqual(fits[1].status, "accepted")
        self.assertEqual(len(fits[1].observations), 10)
        np.testing.assert_allclose(fits[1].xyz, self.xyz[0], atol=.02)
        rows = landmark_rows([edited], fits)
        self.assertEqual((rows[0]["id"], rows[0]["name"]), (-1, "Mark 1"))
        combined = include_landmarks(self.solution, rows, landmark_observations(fits))
        self.assertEqual(combined["frames"][0]["observations"][-1][0], -1)
        self.assertGreater(combined["frames"][2]["observations"][-1][0], 0)
        self.assertEqual(len(combined["points"]), len(self.solution["points"]) + 1)

    def test_requires_camera_translation_and_a_consistent_static_feature(self):
        track = self.tracks[0]
        rotation_only = dict(self.solution, frames=[dict(f, world_from_camera=np.eye(4).tolist())
                                                    for f in self.solution["frames"]])
        self.assertEqual(fit_tracks(rotation_only, [track])[1].status, "low_parallax")
        moving = PointTrack(2, "Moving", 16, {i: Sample(s.x + (i % 2) * 80, s.y + (i % 3) * 50, False)
                                             for i, s in track.samples.items()}, True)
        self.assertEqual(fit_tracks(self.solution, [moving])[2].status, "inconsistent")
        mobile = PointTrack(3, "Independent 2D", 16, track.samples)
        self.assertEqual(fit_tracks(self.solution, [mobile]), {})

    def test_controls_allow_a_verified_camera_correction(self):
        result = refine_camera_with_tracks(self.solution, self.tracks)
        refinement = result["point_track_refinement"]
        self.assertEqual(refinement["accepted_tracks"], 3)
        self.assertEqual(refinement["updated_poses"], 1)
        matrix = result["frames"][self.poor_index]["world_from_camera"]
        np.testing.assert_allclose(matrix, self.true_pose, atol=1e-6)
        self.assertLess(result["summary"]["p95_error_px"], self.solution["summary"]["p95_error_px"])
