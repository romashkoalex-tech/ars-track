import hashlib
import tempfile
import unittest
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from camtrack.preview import preview_keyframes, track_intermediate_frames
from camtrack.project import ShotProject


class PreviewTest(unittest.TestCase):
    def test_sampling_covers_range_edges_and_short_shots(self):
        frames = [{"time_seconds": i * 1001 / 30000} for i in range(247)]
        self.assertEqual(preview_keyframes(frames), list(range(0, 247, 6)))
        self.assertEqual(preview_keyframes(frames[:-2])[-1], 244)
        self.assertEqual(preview_keyframes(frames[:7]), list(range(7)))
        self.assertEqual(preview_keyframes(frames[30:92])[0], 0)

    def test_preview_has_separate_solution_and_scene(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = [{"index": i, "time_seconds": i / 24, "file_name": f"{i}.png"} for i in range(4)]
            p = ShotProject(root, {"version": 1, "fps": "24", "frames": frames, "image_size": [10, 8]})
            p.frames_dir.mkdir()
            cv2.imencode(".png", np.zeros((8, 10), np.uint8))[1].tofile(p.frame_path(0))
            p.save()
            full = {"frames": p.tracking_frames(), "tracking_range": [0, 3], "solve_token": "full"}
            p.save_solution(full)
            full_digest = hashlib.sha256(p.solution_path().read_bytes()).digest()
            p.set_tracking_range(1, 3)
            preview = dict(full, frames=p.tracking_frames(), tracking_range=[1, 3],
                           summary={"profile": "preview"}, solve_token="preview")
            p.save_solution(preview)
            for is_preview, name in [(False, "main.ply"), (True, "draft.ply")]:
                (root / name).touch()
                p.set_splats({"ply": str(root / name)}, preview=is_preview)
            reopened = ShotProject.open(root)
            self.assertEqual(reopened.load_solution()["solve_token"], "full")
            self.assertEqual(reopened.load_solution(preview=True)["tracking_range"], [1, 3])
            self.assertEqual(reopened.load_splat_path().name, "main.ply")
            self.assertEqual(reopened.load_splat_path(preview=True).name, "draft.ply")
            self.assertEqual(hashlib.sha256(p.solution_path().read_bytes()).digest(), full_digest)
            self.assertNotEqual(p.solution_path(True, before_splats=True), p.solution_path(before_splats=True))

    def test_flow_measures_motion_and_leaves_masked_and_untrackable_frames_empty(self):
        rng = np.random.default_rng(12)
        width, height, focal = 640, 400, 480.
        K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.]])
        xy = np.array([(x, y) for y in range(45, 360, 45) for x in range(55, 590, 53)])
        depth = rng.uniform(3.0, 8.0, len(xy))
        xyz = np.column_stack(((xy - [width / 2, height / 2]) / focal, np.ones(len(xy)))) * depth[:, None]
        patches = rng.integers(30, 255, (len(xy), 11, 11), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            masks = root / "masks"
            masks.mkdir()
            frames, centers = [], []
            for i in range(7):
                # The middle of the move deviates from linear interpolation.
                center = np.array([0.022 * i, 0.048 * np.sin(i * np.pi / 6), 0.011 * i])
                centers.append(center)
                uv = cv2.projectPoints(xyz, np.zeros(3), -center, K, None)[0][:, 0]
                plate = np.full((height, width), 20, np.uint8)
                for (x, y), patch in zip(np.rint(uv - 0.5).astype(int), patches):
                    plate[y-5:y+6, x-5:x+6] = patch
                name = f"{i:06d}.png"
                if i == 4:
                    plate.fill(20)
                cv2.imencode(".png", plate)[1].tofile(root / name)
                mask = np.full_like(plate, 0 if i == 2 else 255)
                cv2.imencode(".png", mask)[1].tofile(masks / (name + ".png"))
                pose = np.eye(4)
                pose[:3, 3] = center
                anchor = i in (0, 6)
                obs = [[j, float(u), float(v), 0.] for j, (u, v) in enumerate(uv)] if anchor else []
                frames.append(dict(file_name=name, world_from_camera=pose.tolist() if anchor else None,
                                   camera_id="1" if anchor else None, observations=obs, observation_count=len(obs)))
            s = dict(image_size=[width, height], frames=frames, summary={},
                     points=[dict(id=i, xyz=row.tolist()) for i, row in enumerate(xyz)])
            calibrations = {"1": (K, np.zeros(4))}
            cancelled = Event()
            cancelled.set()
            with self.assertRaises(InterruptedError):
                track_intermediate_frames(s, [0, 6], root, masks, calibrations, lambda _: None, cancelled)
            result = track_intermediate_frames(s, [0, 6], root, masks, calibrations, lambda _: None, None)
            self.assertEqual(result["summary"]["flow_frames"], 3)
            self.assertEqual(result["summary"]["registered_frames"], 5)
            for i in (2, 4):
                self.assertIsNone(frames[i]["world_from_camera"])
            for i in (1, 3, 5):
                self.assertEqual(frames[i]["pose_source"], "optical_flow_pnp")
                np.testing.assert_allclose(np.asarray(frames[i]["world_from_camera"])[:3, 3], centers[i], atol=.022)
            self.assertEqual(sum(p["track_length"] for p in result["points"]),
                             sum(f["observation_count"] for f in frames))
