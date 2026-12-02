"""Safety checks for a report of a possible discontinuity after pose recovery."""

from pathlib import Path
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack import camera_stabilize


def recovered_pan():
    frames = []
    for i in range(48):
        pose = np.eye(4)
        angle = np.deg2rad(i * .7 + (7. if i >= 24 else 0.))
        pose[:3, :3] = cv2.Rodrigues(np.array([0., angle, 0.]))[0]
        frames.append(dict(index=i, plate_index=i, file_name=f"{i:06d}.png", camera_id="1",
                           world_from_camera=pose.tolist(), observations=[[j, 20, 20, 1.] for j in range(35)],
                           pose_source="colmap_recovered" if i >= 20 else "colmap"))
    return dict(
        frames=frames, image_size=[240, 320], summary={"recovered_frames": 28},
        cameras={"1": {"model": "SIMPLE_PINHOLE", "params": [800., 120., 160.], "width": 240, "height": 320}},
        points=[dict(id=i, xyz=[0., 0., 2.]) for i in range(35)],
    )


class CameraStabilizationSafetyTests(unittest.TestCase):
    def test_measured_fast_pan_is_preserved(self):
        solution = recovered_pan()
        first, second = solution["frames"][23:25]
        measured = [dict(observation_count=37, p95_error_px=1.1, world_from_camera=row["world_from_camera"])
                    for row in (second, first)]
        with patch.object(camera_stabilize, "_FlowFrames") as flow, \
                patch.object(camera_stabilize, "_reference", return_value=object()), \
                patch.object(camera_stabilize, "_localize", side_effect=measured) as localize, \
                patch.object(camera_stabilize, "_sparse_fit") as fit:
            flow.return_value.scale = np.ones(2)
            result = camera_stabilize.stabilize_recovered_camera(solution, Path("unused"))
        self.assertIs(result, solution)
        self.assertEqual(localize.call_count, 2)
        fit.assert_not_called()

    def test_seam_outside_recovered_poses_is_ignored(self):
        solution = recovered_pan()
        for frame in solution["frames"]:
            frame["pose_source"] = "colmap_recovered" if frame["index"] < 5 else "colmap"
        with patch.object(camera_stabilize, "_FlowFrames") as flow:
            result = camera_stabilize.stabilize_recovered_camera(solution, Path("unused"))
        self.assertIs(result, solution)
        flow.assert_not_called()

    def test_cancellation_is_propagated(self):
        cancel = Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            camera_stabilize.stabilize_recovered_camera(recovered_pan(), Path("unused"), cancel=cancel)


if __name__ == "__main__":
    unittest.main()
