import sqlite3
import struct
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from camtrack.initial_pair import write_seed_poses
from camtrack.preview import PREVIEW_LEVELS, preview_keyframes, seed_frame_names
from camtrack.solver import TrackingOverrides, _map_from_poses, _solve_model


class DetailedSolveTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        seed = self.root / "coarse"
        seed.mkdir()
        self.seed = seed
        self.names = [f"{i:06}.png" for i in range(6)]
        self.database = self.root / "features.db"
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("CREATE TABLE images (image_id INTEGER, camera_id INTEGER, name TEXT)")
            db.executemany("INSERT INTO images VALUES (?, 7, ?)", enumerate(self.names, 41))
        self.seed_names = {self.names[0], self.names[3], self.names[5]}
        (seed / "cameras.txt").write_text("1 SIMPLE_RADIAL 3840 2160 2700 1920 1080 -0.02\n")
        with (seed / "images.txt").open("w") as output:
            for i, name in enumerate(sorted(self.seed_names) + ["outside.png"], 100):
                output.write(f"{i} 1 0 0 0 .1 .2 .3 1 {name}\n1.5 2.5 123\n")

    def test_only_measured_seed_poses_and_calibration_cross_feature_databases(self):
        out = self.root / "poses"
        matched = write_seed_poses(self.seed, out, self.database)
        self.assertEqual(matched, self.seed_names)
        self.assertEqual((out / "points3D.txt").read_text(), "")
        self.assertEqual((out / "cameras.txt").read_text(), "7 SIMPLE_RADIAL 3840 2160 2700 1920 1080 -0.02\n")
        rows = (out / "images.txt").read_text().splitlines()
        self.assertEqual(rows[1::2], ["", "", ""])
        for row in rows[::2]:
            i, *pose, camera_id, name = row.split()
            self.assertEqual(int(i), self.names.index(name) + 41)
            self.assertEqual(camera_id, "7")
            self.assertEqual(pose, ["1", "0", "0", "0", ".1", ".2", ".3"])

    def test_target_features_are_triangulated_registered_and_adjusted_with_locked_focal(self):
        directory = self.root / "multiscale"
        directory.mkdir()
        operations = []

        def colmap(tool, stage, args, log_dir, progress, cancel):
            operations.append((stage, args))
            if stage == "point_triangulator":
                out = Path(args[args.index("--output_path") + 1])
                (out / "points3D.bin").write_bytes(struct.pack("<Q", 90))
            if stage == "bundle_adjuster":
                out = Path(args[args.index("--output_path") + 1])
                (out / "images.bin").write_bytes(struct.pack("<Q", len(self.names)))

        with patch("camtrack.solver._run_colmap", side_effect=colmap):
            out, count, seeds = _map_from_poses(
                None, self.database, [], self.root, self.seed, directory, self.names,
                "4", False, lambda _: None, None,
            )
        self.assertEqual((count, seeds), (6, 3))
        self.assertTrue((out / "images.bin").is_file())
        self.assertEqual([stage for stage, _ in operations], [
            "matches_importer", "point_triangulator", "image_registrator", "point_triangulator", "bundle_adjuster",
        ])

        def option(i, key):
            args = operations[i][1]
            return args[args.index(key) + 1]

        self.assertEqual(option(1, "--clear_points"), "1")
        self.assertEqual(option(2, "--Mapper.structure_less_registration_fallback"), "0")
        self.assertEqual(option(3, "--clear_points"), "0")
        self.assertEqual(option(4, "--BundleAdjustment.refine_focal_length"), "0")
        pairs = {tuple(line.split()) for line in (directory / "pairs.txt").read_text().splitlines()}
        self.assertIn((self.names[0], self.names[5]), pairs)
        self.assertIn((self.names[2], self.names[3]), pairs)
        self.assertFalse(any(a == b for a, b in pairs))

    def test_forward_motion_tries_sparse_seed_before_exhaustive_retry_and_honors_fixed_focal(self):
        names = self.names
        seeds = names[::2]
        invocations = []

        def record(tool, stage, args, log_dir, progress, cancel):
            invocations.append((stage, args))

        def forward(tool, database, matcher, mapper, directory, names, *args):
            return (directory, len(names)) if len(names) == len(seeds) else (None, 0)

        root = self.root / "solve"
        with (
            patch("camtrack.solver._run_colmap", side_effect=record),
            patch("camtrack.solver.find_forward_pairs", return_value=[((1, 3), (names[0], names[2]))]),
            patch("camtrack.solver._map_forward", side_effect=forward),
            patch("camtrack.solver._map_sparse", side_effect=AssertionError("redundant standard retry")),
            patch("camtrack.solver._map_from_poses", return_value=(self.seed, len(names), len(seeds))) as transfer,
        ):
            _, model, info = _solve_model(
                None, self.root, self.root / "frames.txt", root, (3840, 2160), names,
                use_gpu=True, camera_model="SIMPLE_RADIAL", focal_px=2500, masks_dir=None,
                feature_max_size=3840, quality=None, seed_frames=seeds, progress=lambda _: None, cancel=None,
            )
        self.assertEqual(model, self.seed)
        self.assertEqual(info["initialization"], "multiscale_colmap")
        self.assertIs(transfer.call_args.args[-3], False)
        extractors = [args for stage, args in invocations if stage == "feature_extractor"]
        self.assertEqual(len(extractors), 2)
        for args in extractors:
            self.assertEqual(args[args.index("--ImageReader.camera_params") + 1], "2500,1920.0,1080.0,0.0")
            self.assertNotIn("--ImageReader.default_focal_length_factor", args)

    def test_advanced_flags_reach_coarse_and_target_extractors_and_pair_matchers(self):
        overrides = TrackingOverrides(max_features=5200, max_matches=8192, match_overlap=4,
                                      sift_peak_threshold=.004, sift_match_ratio=.74, guided_matching=True)
        seeds = self.names[::2]
        commands = []
        forward_matchers = []

        def record(_tool, stage, args, *_options):
            commands.append((stage, dict(zip(args[::2], args[1::2]))))

        def forward(_tool, _database, matcher, _mapper, directory, names, *_options):
            forward_matchers.append(dict(zip(matcher[::2], matcher[1::2])))
            return (directory, len(names)) if names == seeds else (None, 0)

        with (
            patch("camtrack.solver._run_colmap", side_effect=record),
            patch("camtrack.solver.find_forward_pairs", return_value=[((1, 3), (seeds[0], seeds[1]))]),
            patch("camtrack.solver._map_forward", side_effect=forward),
            patch("camtrack.solver._map_sparse", side_effect=AssertionError("unexpected fallback")),
            patch("camtrack.solver._map_from_poses", return_value=(self.seed, len(self.names), len(seeds))) as transfer,
        ):
            _solve_model(None, self.root, self.root / "frames.txt", self.root / "advanced", (3840, 2160), self.names,
                         use_gpu=True, camera_model="SIMPLE_RADIAL", focal_px=2500, masks_dir=None,
                         feature_max_size=3840, quality=PREVIEW_LEVELS["detailed"], seed_frames=seeds,
                         tracking_overrides=overrides, progress=lambda _: None, cancel=None)
        extraction = [arguments for stage, arguments in commands if stage == "feature_extractor"]
        sequential = [arguments for stage, arguments in commands if stage == "sequential_matcher"]
        self.assertEqual(len(extraction), 2)
        self.assertEqual([args["--SequentialMatching.overlap"] for args in sequential], ["4", "2"])
        for args in extraction:
            self.assertEqual(args["--SiftExtraction.max_num_features"], "5200")
            self.assertEqual(args["--SiftExtraction.peak_threshold"], "0.004")
        pair_args = transfer.call_args.args[2]
        for args in [*sequential, *forward_matchers, dict(zip(pair_args[::2], pair_args[1::2]))]:
            self.assertEqual(args["--FeatureMatching.max_num_matches"], "8192")
            self.assertEqual(args["--SiftMatching.max_ratio"], "0.74")
            self.assertEqual(args["--FeatureMatching.guided_matching"], "1")

    def test_presets_sample_the_clip_and_seed_poses_overlap_target_shot(self):
        frames = [{"time_seconds": i * 1001 / 30000, "file_name": f"{i + 48:06d}.png"} for i in range(247)]
        sampled_counts = []
        for level in PREVIEW_LEVELS.values():
            keys = preview_keyframes(frames, level)
            sampled_counts.append(len(keys))
            self.assertEqual((keys[0], keys[-1]), (0, len(frames) - 1))
            self.assertEqual(keys, sorted(set(keys)))
            seeds = seed_frame_names(frames, keys)
            targets = {frames[i]["file_name"] for i in keys}
            self.assertGreaterEqual(len(set(seeds) & targets), max(3, len(seeds) // 3))
        self.assertEqual(sampled_counts, sorted(set(sampled_counts)))
        # Only two exact overlaps force sparse poses onto measured target frames.
        sparse_targets = [0, 7, 17, 27, 37, 47, 57, 67, 77, 87, 97, 107, 117, 127, 137, 147, 157, 167, 246]
        target_names = {frames[i]["file_name"] for i in sparse_targets}
        self.assertTrue(set(seed_frame_names(frames, sparse_targets)) <= target_names)


if __name__ == "__main__":
    unittest.main()
