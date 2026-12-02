import sqlite3
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock

import numpy as np

from camtrack.camera_recovery import recover_native_model


def write_model(folder, frames, *, move=None, invert=None, calibration=b"lens"):
    folder.mkdir(exist_ok=True)
    poses = bytearray(struct.pack("<Q", len(frames)))
    for name, image_id in frames.items():
        qw = -1. if name == invert else 1.
        tx = 100. if name == move else float(image_id)
        poses.extend(struct.pack("<I7dI", image_id, qw, 0., 0., 0., tx, 0., 0., 1))
        poses.extend(name.encode("utf-8") + b"\0" + struct.pack("<Q", 0))
    (folder / "images.bin").write_bytes(poses)
    (folder / "cameras.bin").write_bytes(calibration)


class NativeCameraRecoveryTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.names = [f"{i:04}.png" for i in range(6)]
        self.ids = {name: i + 1 for i, name in enumerate(self.names[:-1])}
        self.original = {self.names[i]: self.ids[self.names[i]] for i in (0, 2, 4)}
        self.model = self.root / "model"
        write_model(self.model, self.original)
        self.database = self.root / "features.db"
        database = sqlite3.connect(self.database)
        with database:
            database.execute("CREATE TABLE images (name TEXT, image_id INTEGER)")
            database.execute("CREATE TABLE two_view_geometries (pair_id INTEGER)")
            database.executemany("INSERT INTO images VALUES (?, ?)", self.ids.items())
        database.close()

    def recover(self, run, match=None, cancel=None):
        return recover_native_model(database=self.database, model=self.model, frames_dir=self.root,
                                    names=self.names, work_dir=self.root / "out", masks_dir=None, threads="1",
                                    run=run, match=match or Mock(), read_image=lambda *_: np.zeros((8, 8), np.uint8),
                                    progress=lambda _: None, cancel=cancel)

    def test_preserves_originals_and_keeps_the_last_verified_growth(self):
        initial_database = self.database.read_bytes()
        initial_model = (self.model / "images.bin").read_bytes()
        recovered = self.names[1]
        new_frames = {**self.original, recovered: self.ids[recovered]}
        matched_pairs = set()

        def match(args, pairs, _folder):
            self.assertNotEqual(Path(args[1]), self.database)
            matched_pairs.update(tuple(line.split()) for line in pairs.read_text(encoding="utf-8").splitlines())

        def run(command, args, folder):
            values = dict(zip(args[::2], args[1::2]))
            self.assertEqual(values["--Mapper.fix_existing_frames"], "1")
            self.assertEqual(values["--Mapper.ba_refine_focal_length"], "0")
            output = Path(values["--output_path"])
            if command == "point_triangulator":
                write_model(output, new_frames, calibration=b"unexpected calibration")
            elif folder.name == "existing_matches":
                self.assertEqual(values["--Mapper.abs_pose_min_num_inliers"], "30")
                write_model(output, new_frames, move=self.names[0])
            else:
                write_model(output, new_frames, invert=self.names[2])

        result = self.recover(run, match)

        self.assertEqual(result.original_names, set(self.original))
        self.assertEqual(result.recovered_names, {recovered})
        self.assertEqual(result.model.parent.name, "visual_pairs")
        self.assertEqual(result.summary["remaining_missing_frames"], 2)
        self.assertEqual([step["status"] for step in result.summary["stages"]],
                         ["failed", "accepted", "failed", "failed"])
        self.assertIn((recovered, self.names[0]), matched_pairs)
        self.assertIn((recovered, self.names[4]), matched_pairs)
        self.assertFalse(any(self.names[-1] in pair for pair in matched_pairs))
        self.assertEqual(self.database.read_bytes(), initial_database)
        self.assertEqual((self.model / "images.bin").read_bytes(), initial_model)

    def test_failure_before_registration_keeps_the_input_model(self):
        run = Mock(side_effect=OSError("native executable unavailable"))
        attempted_pairs = []

        def match(_args, pairs, _folder):
            attempted_pairs.append(set(pairs.read_text(encoding="utf-8").splitlines()))
            raise OSError("native matcher unavailable")

        result = self.recover(run, match)
        self.assertEqual(result.model, self.model)
        self.assertEqual(result.database, self.database)
        self.assertFalse(result.recovered_names)
        self.assertEqual(result.summary["registered_frames"], 3)
        self.assertEqual(len(attempted_pairs), 3)
        self.assertTrue(attempted_pairs[0] & attempted_pairs[1])

    def test_cancellation_interrupts_recovery(self):
        cancel = Event()

        def cancel_registration(*_args):
            cancel.set()
            raise InterruptedError("interrupted")

        register = Mock(side_effect=cancel_registration)
        with self.assertRaises(InterruptedError):
            self.recover(register, cancel=cancel)
        register.assert_called_once()
