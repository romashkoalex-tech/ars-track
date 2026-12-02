"""Exercise pose recovery across calculation, cached reads and camera ranges."""

from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from camtrack.camera_gaps import INTERPOLATED_POSE, fill_camera_gaps
from camtrack.graph_runtime import GraphRunner
from camtrack.graph_shot import (
    _CACHE_VERSION, _crop_camera, _footage_stamp, _legacy_camera, _project_with_range, _solution_key, _stamp,
)
from camtrack.graph_types import Clip, Context
from camtrack.node_graph import Graph, Link, Node
from camtrack.preview import DEFAULT_QUALITY
from camtrack.project import ShotProject, write_json
from camtrack.splats import _scene_frames


def _pose(yaw, xyz):
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = xyz
    return [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def _solution(timeline, gaps):
    frames = []
    for i, frame in enumerate(timeline):
        posed = i not in gaps
        frames.append(dict(frame, camera_id="1" if posed else None,
                           world_from_camera=_pose(2 * i, (i, 0, 0)) if posed else None,
                           observations=[[j, 10., 10., .2] for j in range(8)] if posed else [],
                           observation_count=8 if posed else 0, p95_error_px=.2 if posed else None))
    return {"frames": frames, "image_size": [96, 54],
            "cameras": {"1": {"model": "SIMPLE_PINHOLE", "width": 96, "height": 54, "params": [60., 48., 27.]}},
            "points": [],
            "summary": {"registered_frames": len(frames) - len(gaps), "total_frames": len(frames),
                        "p95_error_px": .2}}


def _timeline(length):
    return [dict(index=i, plate_index=80 + i, time_seconds=i / 24, file_name=f"{i:06d}.png")
            for i in range(length)]


class CameraGapTest(unittest.TestCase):
    def test_estimates_shortest_rotation_and_position_using_time(self):
        raw = _solution(_timeline(4), {1, 2})
        frames = raw["frames"]
        frames[0].update(world_from_camera=_pose(170, (0, 0, 0)), time_seconds=0.)
        frames[1]["time_seconds"] = .025
        frames[2]["time_seconds"] = .075
        frames[3].update(world_from_camera=_pose(-170, (4, 8, -2)), time_seconds=.1)
        result = fill_camera_gaps(raw)
        recovery = result["frames"][1:3]
        np.testing.assert_allclose(recovery[0]["world_from_camera"], _pose(175, (1, 2, -.5)), atol=1e-12)
        np.testing.assert_allclose(recovery[1]["world_from_camera"], _pose(-175, (3, 6, -1.5)), atol=1e-12)
        for frame in recovery:
            self.assertEqual(frame["pose_source"], INTERPOLATED_POSE)
            self.assertEqual(frame["interpolation_anchors"], [80, 83])
            self.assertEqual(frame["observation_count"], 0)
            self.assertFalse(frame["observations"])
            self.assertIsNone(frame["median_error_px"])
            self.assertIsNone(frame["p95_error_px"])
        self.assertIs(result["frames"][0], frames[0])
        self.assertIs(result["frames"][3], frames[3])
        self.assertIsNone(frames[1]["world_from_camera"])
        self.assertEqual(result["summary"], dict(raw["summary"], posed_frames=4, interpolated_frames=2))
        self.assertIs(fill_camera_gaps(result), result)
        self.assertIs(fill_camera_gaps(raw, 0), raw)

    def test_leaves_unanchored_and_long_gaps_incomplete(self):
        gaps = {0, 1, 3, 5, 6, 7, 8, 9, 11, 12}
        raw = _solution(_timeline(13), gaps)
        by_limit = {limit: [i for i, frame in enumerate(fill_camera_gaps(raw, limit)["frames"])
                            if frame.get("pose_source") == INTERPOLATED_POSE] for limit in (3, 5)}
        self.assertEqual(by_limit, {3: [3], 5: [3, 5, 6, 7, 8, 9]})

    def test_rejects_unsafe_calibration_anchors_and_timing(self):
        cases = (
            (2, "camera_id", "2"),
            (2, "observations", [[1, 10., 10., .2]]),
            (2, "p95_error_px", float("nan")),
            (2, "p95_error_px", 10.),
            (2, "world_from_camera", _pose(90, (3, 0, 0))),
            (2, "world_from_camera", [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
            (2, "world_from_camera", [[1, 0], [0, 1]]),
            (2, "pose_source", INTERPOLATED_POSE),
            (1, "plate_index", 101),
            (1, "time_seconds", 0.),
        )
        for index, field, value in cases:
            with self.subTest(field=field, index=index, value=value):
                raw = _solution(_timeline(3), {1})
                raw["cameras"]["2"] = raw["cameras"]["1"]
                raw["frames"][index][field] = value
                self.assertIs(fill_camera_gaps(raw), raw)
        raw = _solution(_timeline(3), {1})
        raw["cameras"]["1"]["params"][0] = 0.
        self.assertIs(fill_camera_gaps(raw), raw)
        with self.assertRaises(ValueError):
            fill_camera_gaps(raw, 13)

    def test_reuses_old_cache_and_counts_clipped_poses(self):
        with TemporaryDirectory() as directory:
            timeline = [dict(index=i, file_name=f"{i:06d}.png", time_seconds=i / 24) for i in range(7)]
            project = ShotProject(Path(directory), dict(version=1, title="Fixture", fps="24/1",
                                                        frames=timeline, image_size=[96, 54]))
            project.frames_dir.mkdir()
            for i in range(7):
                project.frame_path(i).write_bytes(b"Fixture data. This test checks saved poses.")
            graph = Graph((Node("footage", "footage", 0, 0), Node("solve", "solve_camera", 200, 0)),
                          (Link("footage", "image", "solve", "image"),))
            ctx = Context(project, graph)
            clip = GraphRunner(ctx).evaluate("footage")
            options = {"camera_model": "SIMPLE_RADIAL", "focal_px": None, "feature_max_size": None,
                       "use_gpu": True, "preview_quality": DEFAULT_QUALITY, "preview": False}
            signature = _stamp(_CACHE_VERSION, "solve", _footage_stamp(clip), options, [], [])
            raw = dict(_solution(project.tracking_frames(), {2, 3}), graph_signature=signature, solve_token="old")
            path = ctx.node_dir("solve") / "cache" / (signature + ".json")
            path.parent.mkdir(parents=True)
            write_json(path, raw)
            data = path.read_bytes()
            with patch("camtrack.nodes.solve_camera.find_colmap") as find:
                camera = GraphRunner(ctx).evaluate("solve")
                disabled = GraphRunner(replace(ctx, graph=graph.edit("solve", interpolate_gap=0))).evaluate("solve")
            find.assert_not_called()
            with patch("camtrack.nodes.solve_camera.find_colmap", return_value=Path("colmap.exe")), \
                    patch("camtrack.nodes.solve_camera.solve_shot", return_value=raw.copy()) as solve:
                rerun = GraphRunner(replace(ctx, execute=True)).evaluate("solve")
            solve.assert_called_once()
            self.assertEqual(path.read_bytes(), data)
            self.assertNotEqual(rerun.solution["graph_signature"], signature)
            self.assertEqual(disabled.tracking_gaps, (2, 3))
            self.assertEqual(rerun.tracking_gaps, ())
            self.assertEqual(camera.tracking_gaps, ())
            self.assertEqual(camera.solution["solve_token"], "old")
            self.assertEqual(_solution_key(camera.solution, measured=True), _solution_key(raw))
            self.assertNotEqual(_solution_key(camera.solution), _solution_key(raw))
            self.assertEqual([f["plate_index"] for f in _scene_frames(camera.solution, 7)], [0, 1, 4, 5, 6])

            trimmed = _crop_camera(camera, Clip(_project_with_range(project, (2, 5)))).solution
            stats = trimmed["summary"]
            self.assertEqual(tuple(stats[k] for k in ("registered_frames", "interpolated_frames", "posed_frames",
                                                       "total_frames")), (2, 2, 4, 4))
            interpolated_only = _crop_camera(camera, Clip(_project_with_range(project, (2, 3)))).solution["summary"]
            self.assertEqual(interpolated_only["registered_frames"], 0)
            self.assertIsNone(interpolated_only["p95_error_px"])
            cropped = _crop_camera(camera, Clip(_project_with_range(project, (4, 6)))).solution
            self.assertNotIn("pose_interpolation", cropped)
            self.assertEqual(cropped["summary"]["interpolated_frames"], 0)

            project.save_solution(raw)
            self.assertEqual(_legacy_camera(project).tracking_gaps, ())
            self.assertIsNone(project.load_solution()["frames"][2]["world_from_camera"])


if __name__ == "__main__":
    unittest.main()
