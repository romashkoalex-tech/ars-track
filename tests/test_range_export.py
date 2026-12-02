import json
import re
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from camtrack.exporter import export_shot
from camtrack.project import ShotProject, write_json


class RangeExportTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        rate = Fraction(24000, 1001)
        frames = [{"index": index, "time_seconds": float(index / rate),
                   "file_name": f"{index:06d}.png", "source_frame": index * 2,
                   "source_time_seconds": 10 + float(index / rate)} for index in range(7)]
        self.project = ShotProject(self.root, {
            "version": 1, "fps": str(rate), "image_size": [32, 24], "frames": frames,
        })
        self.project.frames_dir.mkdir()
        for frame in frames:
            image = np.full((24, 32, 3), frame["index"] * 30, dtype=np.uint8)
            cv2.imencode(".png", image)[1].tofile(self.project.frames_dir / frame["file_name"])
        self.project.save()

    def solution(self, frames):
        return {
            "image_size": [32, 24], "points": [],
            "cameras": {"1": {"model": "PINHOLE", "width": 32, "height": 24, "params": [26, 26, 16, 12]}},
            "frames": [dict(frame, camera_id=1, world_from_camera=np.eye(4).tolist()) for frame in frames],
        }

    def test_selection_preserves_legacy_full_shot_solution(self):
        # Older project files have neither tracking_range nor plate_index.
        write_json(self.root / "solution.json", self.solution(self.project.frames))
        self.project.set_tracking_range(2, 5)
        project = ShotProject.open(self.root)
        original = project.load_solution()
        self.assertEqual(original["tracking_range"], [0, 6])
        self.assertEqual([frame["plate_index"] for frame in original["frames"]], list(range(7)))
        self.assertEqual(project.tracking_range, (2, 5))
        with self.assertRaises(ValueError):
            project.set_tracking_range(2, 2)
        self.assertEqual(ShotProject.open(self.root).tracking_range, (2, 5))

    def test_export_aligns_subset_camera_plate_and_gap_at_fractional_rate(self):
        self.project.set_tracking_range(2, 5)
        solution = self.solution(self.project.tracking_frames())
        solution["frames"][1]["world_from_camera"] = None
        result = export_shot(solution, self.project.frames_dir, self.root / "export",
                             fps=self.project.fps, make_ae=True, make_fbx=False, make_blend=False,
                             undistort=True)
        metadata = json.loads(Path(result["json"]).read_bytes())
        self.assertEqual(metadata["tracking_range"], [2, 5])
        self.assertEqual(metadata["coverage"]["unregistered_frame_indices"], [1])
        self.assertEqual(metadata["coverage"]["unregistered_plate_indices"], [3])
        for local, frame in enumerate(metadata["frames"]):
            self.assertEqual((frame["index"], frame["plate_index"], frame["source_frame"]),
                             (local, local + 2, (local + 2) * 2))
            self.assertAlmostEqual(frame["time_seconds"], local * 1001 / 24000)
            self.assertAlmostEqual(frame["plate_time_seconds"], (local + 2) * 1001 / 24000)
            exported = self.root / "export" / frame["undistorted_file"]
            self.assertEqual(exported.read_bytes(), self.project.frame_path(local + 2).read_bytes())

        script = Path(result["jsx"]).read_text(encoding="utf-8-sig")
        header = json.loads(re.search(r"var shot = (.+);", script).group(1))
        samples = json.loads(re.search(r"var samples = (\[.*?\]);", script, re.DOTALL).group(1))
        self.assertEqual((header["fpsN"], header["fpsD"], header["startFrame"]), (24000, 1001, 2))
        self.assertEqual(header["plate"], metadata["frames"][0]["undistorted_file"])
        self.assertEqual([sample is None for sample in samples], [False, True, False, False])
