"""Exercise isolated node edits, clip bounds, solver caching and typed scene outputs."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack import splats
from camtrack.graph_runtime import GraphRunner
from camtrack.graph_shot import _CACHE_VERSION, _footage_stamp, _solution_key, _stamp, edit_project, evaluate_shot, read_tracking_mask
from camtrack.graph_types import Camera, Clip, Context, FrameStream, Splats, Tracks
from camtrack.node_graph import Graph, Node
from camtrack.node_render import MatteValue
from camtrack.nodes.solve_camera import SPEC as SOLVE_SPEC
from camtrack.point_tracks import PointTrack, Sample
from camtrack.preview import DEFAULT_QUALITY
from camtrack.project import ShotProject, write_json
from camtrack.scene_cubes import SceneCube
from camtrack.spatial_tracks import TrackFit


class ShotGraphTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(self._cleanup, temporary)
        self.root = Path(temporary.name)
        frames = [dict(index=i, time_seconds=i / 24, file_name=f"{i:06d}.png") for i in range(6)]
        self.project = ShotProject(self.root, dict(version=1, title="Graph shot", fps="24/1", frames=frames,
                                                  image_size=[64, 36], tracking_range=[0, 5]))
        self.project.frames_dir.mkdir()
        for frame in frames:
            cv2.imencode(".png", np.zeros((36, 64, 3), dtype=np.uint8))[1].tofile(
                self.project.frame_path(frame["index"]))
        self.project.save()
        kinds = ("footage", "clip_range", "tracking_mask", "tracks", "project_camera", "solve_camera", "align_scene",
                 "primitives", "build_splats", "refine_camera", "undistort")
        graph = Graph(tuple(Node(kind, kind, 0, 0) for kind in kinds)).add("tracks", 1, 1)
        self.ctx = Context(self.project, graph)
        self.clip = self.evaluate("footage")

    @staticmethod
    def _cleanup(temporary):
        # A Windows file scanner can briefly retain a newly published mask directory.
        for attempt in range(5):
            try:
                temporary.cleanup()
                return
            except OSError as exc:
                if getattr(exc, "winerror", None) != 145 or attempt == 4:
                    raise
                time.sleep(.06)

    def evaluate(self, ident, inputs=None, *, context=None, **params):
        ctx = context or self.ctx
        node = ctx.graph.node(ident)
        if params:
            node = replace(node, params={**node.params, **params})
        return evaluate_shot(ctx, node, inputs or {})

    def solution(self, frames):
        size = list(self.project.image_size)
        return {"image_size": size,
                "cameras": {"1": {"model": "SIMPLE_PINHOLE", "width": size[0], "height": size[1],
                                  "params": [52., 32., 18.]}},
                "frames": [dict(frame, world_from_camera=np.eye(4).tolist(), camera_id=1,
                                observations=[[1, 20., 14., .1]]) for frame in frames],
                "points": [{"id": 1, "xyz": [1., 0., 3.], "rgb": [96, 96, 96]}],
                "summary": {"profile": "full", "registered_frames": len(frames), "total_frames": len(frames)},
                "solve_token": "saved-camera"}

    def test_legacy_camera_crops_with_local_timing_and_corrected_clip_is_explicit(self):
        self.project.save_solution(self.solution(self.project.tracking_frames()))
        trimmed = self.evaluate("clip_range", {"image": self.clip}, first=2, last=5)
        self.assertEqual(trimmed.project.tracking_range, (1, 4))
        self.assertIsNone(trimmed.camera)
        camera = self.evaluate("project_camera", {"image": trimmed})
        self.assertEqual(camera.clip.project.tracking_range, (1, 4))
        self.assertEqual([row["index"] for row in camera.solution["frames"]], [0, 1, 2, 3])
        self.assertEqual([row["plate_index"] for row in camera.solution["frames"]], [1, 2, 3, 4])
        corrected = self.evaluate("undistort", {"image": trimmed, "camera": camera})
        self.assertEqual(corrected.camera.solution["solve_token"], "saved-camera")
        self.assertIsNone(corrected.camera.clip.camera)
        self.assertEqual(self.project.tracking_range, (0, 5))
        with self.assertRaises(ValueError):
            self.evaluate("solve_camera", {"image": corrected}, context=replace(self.ctx, execute=True))

    def test_graph_tracks_and_effective_masks_edit_separate_workspaces(self):
        node = self.ctx.graph.node("tracks")
        trimmed = self.evaluate("clip_range", {"image": self.clip}, first=2, last=5)
        scope = edit_project(self.ctx, node, trimmed, create=True)
        scope.save_point_tracks([PointTrack(1, "Reference", 8, {0: Sample(13., 11., True), 1: Sample(14., 11., True)})])
        tracks = self.evaluate("tracks", {"image": trimmed})
        self.assertEqual(tuple(tracks.tracks[0].samples), (1,))
        self.assertEqual(scope.frames_dir, self.project.frames_dir)
        self.assertEqual(self.evaluate(self.ctx.graph.nodes[-1].id, {"image": trimmed}).tracks, ())
        self.assertNotIn("point_tracks", self.project.data)

        scope = edit_project(self.ctx, self.ctx.graph.node("tracking_mask"), trimmed, create=True)
        pixels = np.full((36, 64), 255, dtype=np.uint8)
        pixels[3, 4] = 0
        scope.save_mask(1, pixels)
        scope.data["excluded_observations"] = {scope.frames[1]["file_name"]: [[49, 16]]}
        scope.save()
        alpha = np.zeros((36, 64), dtype=np.float32)
        alpha[:, 18:30] = .8
        samples = []

        def read(index, **_options):
            samples.append(index)
            return MatteValue(alpha)

        stream = FrameStream("matte", trimmed, read, fingerprint="foreground")
        inputs = {"image": trimmed, "alpha": stream}
        with self.assertRaises(ValueError):
            self.evaluate("tracking_mask", inputs)
        mask = self.evaluate("tracking_mask", inputs, context=replace(self.ctx, execute=True))
        effective = read_tracking_mask(mask, 1)
        self.assertEqual((effective[3, 4], effective[16, 49], effective[11, 20], effective[0, 0]), (0, 0, 0, 255))
        self.assertEqual(self.evaluate("tracking_mask", inputs).directory, mask.directory)
        self.assertEqual(samples, [1, 2, 3, 4])
        self.assertFalse(self.project.masks_dir.exists())

    def test_preview_quality_is_applied_only_to_preview_and_legacy_full_cache_loads(self):
        quality = next(item for item in SOLVE_SPEC.parameters if item.key == "quality")
        self.assertEqual(quality.visible_when, ("profile", "preview"))
        non_default = next(value for _, value in quality.choices if value != DEFAULT_QUALITY)
        inputs = {"image": self.clip}
        run = replace(self.ctx, execute=True)
        with patch("camtrack.nodes.solve_camera.find_colmap", return_value=Path("colmap")), patch(
                "camtrack.nodes.solve_camera.solve_shot",
                side_effect=lambda _images, _work, frames, **_: self.solution(frames)) as solve:
            full = self.evaluate("solve_camera", inputs, context=run, quality=non_default)
            actual = solve.call_args.kwargs
            self.assertFalse(actual["preview"])
            self.assertEqual(actual["preview_quality"], DEFAULT_QUALITY)

            # Simulate a full solve cached by the release that hashed its hidden preview setting.
            options = {key: actual[key] for key in ("camera_model", "focal_px", "feature_max_size", "use_gpu", "preview")}
            legacy = _stamp(_CACHE_VERSION, "solve", _footage_stamp(self.clip),
                            {**options, "preview_quality": non_default}, [], [])
            cache = self.ctx.node_dir("solve_camera") / "cache"
            canonical = cache / (full.solution["graph_signature"] + ".json")
            saved = json.loads(canonical.read_text(encoding="utf-8"))
            write_json(cache / (legacy + ".json"), {**saved, "graph_signature": legacy})
            canonical.unlink()
            reread = self.evaluate("solve_camera", inputs)
            self.assertEqual(reread.solution["solve_token"], full.solution["solve_token"])
            self.assertEqual(solve.call_count, 1)

            self.evaluate("solve_camera", inputs, context=run, profile="preview", quality=non_default)
            self.assertTrue(solve.call_args.kwargs["preview"])
            self.assertEqual(solve.call_args.kwargs["preview_quality"], non_default)

    def test_advanced_tracking_separates_active_cache_and_ignores_disabled_values(self):
        custom = {"max_features": 5200, "max_matches": 8192, "match_overlap": 4,
                  "sift_peak_threshold": .004, "sift_match_ratio": .74, "guided_matching": True}
        fields = {item.key: item for item in SOLVE_SPEC.parameters}
        self.assertTrue(all(fields[key].visible_when == ("advanced", True) for key in custom))
        inputs = {"image": self.clip}
        run = replace(self.ctx, execute=True)

        def solve_fixture(_images, _work, frames, **options):
            if options["cancel"] is not None:
                options["cancel"].set()
            return self.solution(frames)

        with patch("camtrack.nodes.solve_camera.find_colmap", return_value=Path("colmap")), patch(
                "camtrack.nodes.solve_camera.solve_shot", side_effect=solve_fixture) as solve:
            baseline = self.evaluate("solve_camera", inputs, context=run, **custom)
            self.assertNotIn("tracking_overrides", solve.call_args.kwargs)
            self.assertEqual(self.evaluate("solve_camera", inputs, advanced=True).solution["solve_token"],
                             baseline.solution["solve_token"])
            altered = self.evaluate("solve_camera", inputs, context=run, advanced=True, **custom)
            self.assertEqual(solve.call_args.kwargs["tracking_overrides"].record(), custom)
            self.assertNotEqual(altered.solution["solve_token"], baseline.solution["solve_token"])
            self.assertEqual(self.evaluate("solve_camera", inputs, **custom).solution["solve_token"],
                             baseline.solution["solve_token"])
            self.assertEqual(solve.call_count, 2)

            changed = {**custom, "max_features": 6800}
            with self.assertRaises(InterruptedError):
                self.evaluate("solve_camera", inputs, context=replace(run, cancel=Event()), advanced=True, **changed)
            with self.assertRaises(ValueError):
                self.evaluate("solve_camera", inputs, advanced=True, **changed)
            self.assertEqual(self.evaluate("solve_camera", inputs, advanced=True, **custom).solution["solve_token"],
                             altered.solution["solve_token"])

    def test_solve_scene_and_splats_keep_connected_lineage(self):
        trimmed = self.evaluate("clip_range", {"image": self.clip}, first=2, last=5)
        inputs = {"image": trimmed}
        run = replace(self.ctx, execute=True)
        with patch("camtrack.nodes.solve_camera.find_colmap", return_value=Path("colmap")), patch(
                "camtrack.nodes.solve_camera.solve_shot", side_effect=lambda _images, _work, frames, **_: self.solution(frames)) as solve:
            with self.assertRaises(ValueError):
                self.evaluate("solve_camera", inputs)
            solve.assert_not_called()
            camera = self.evaluate("solve_camera", inputs, context=run)
            cached = self.evaluate("solve_camera", inputs)
            self.assertEqual(cached.solution["solve_token"], camera.solution["solve_token"])
            alternate = self.evaluate("solve_camera", inputs, context=run, gpu=False)
            self.assertNotEqual(alternate.solution["solve_token"], camera.solution["solve_token"])
            self.assertEqual(solve.call_count, 2)
        self.assertFalse(self.project.solution_path().exists())

        scene_tool = edit_project(self.ctx, self.ctx.graph.node("align_scene"), camera.clip, camera, create=True)
        scene_tool.set_scene_alignment({"picks": {"origin": 1}})
        aligned = self.evaluate("align_scene", {"camera": camera})
        np.testing.assert_array_equal(aligned.alignment.origin, (1., 0., 3.))
        self.assertIsNone(self.evaluate("align_scene", {"camera": alternate}).alignment)
        scene_tool = edit_project(self.ctx, self.ctx.graph.node("primitives"), aligned.clip, aligned, create=True)
        cube = SceneCube(1, (2., 1., 0.), (1., 1., 1.))
        scene_tool.set_test_cubes([cube])
        dressed = self.evaluate("primitives", {"camera": aligned})
        self.assertEqual(dressed.cubes, (cube,))
        self.assertIs(dressed.alignment, aligned.alignment)

        def train(solution, _images, directory, *, engine, representation="3dgs", **_options):
            directory.mkdir()
            ply = directory / "scene.ply"
            ply.write_bytes(b"PLY fixture")
            return {"ply": str(ply), "gaussians": 1, "backend": "gsplat" if engine == "auto" else engine,
                    "representation": representation,
                    "source_solve_token": solution["solve_token"]}

        def train_splats(**options):
            return self.evaluate("build_splats", {"camera": dressed}, **options)["splats"]

        with patch("camtrack.nodes.build_splats.splats.build_splats", side_effect=train) as build:
            training = train_splats(context=run)
            self.assertEqual(training.info["source_solve_token"], camera.solution["solve_token"])
            self.assertEqual(train_splats().path, training.path)
            build.assert_called_once()
            self.assertEqual(build.call_args.kwargs["preset"], "custom")
            self.assertEqual(build.call_args.kwargs["engine"], "auto")
            detail = train_splats(context=run, preset="detailed")
            self.assertNotEqual(detail.path, training.path)
            self.assertEqual(build.call_args.kwargs["preset"], "detailed")
            self.assertGreater(build.call_args.kwargs["max_side"], 1280)
            self.assertEqual(train_splats(preset="detailed").path, detail.path)
            self.assertEqual(build.call_count, 2)
            brush = train_splats(context=run, engine="brush")
            self.assertNotEqual(brush.path, training.path)
            self.assertEqual(brush.info["backend"], "brush")
            self.assertEqual(train_splats(engine="brush").path, brush.path)
            self.assertEqual(train_splats().path, training.path)
            self.assertEqual(build.call_count, 3)
            existing = train_splats(context=run, engine="gsplat", steps=925)
            self.assertEqual(train_splats(steps=925).path, existing.path)
            self.assertEqual(build.call_count, 4)
            surface = train_splats(context=run, representation="2dgs")
            self.assertNotEqual(surface.path, training.path)
            self.assertEqual(build.call_args.kwargs["engine"], "auto")
            self.assertEqual(build.call_args.kwargs["representation"], "2dgs")
            self.assertEqual(train_splats(representation="2dgs", engine="gsplat").path, surface.path)
            self.assertEqual(train_splats().path, training.path)
            with self.assertRaisesRegex(ValueError, "2DGS"):
                train_splats(context=run, representation="2dgs", engine="brush")
            self.assertEqual(build.call_count, 5)
            vulkan_surface = train_splats(context=run, representation="2dgs", engine="spirula")
            self.assertNotEqual(vulkan_surface.path, surface.path)
            self.assertEqual(vulkan_surface.info["backend"], "spirula")
            self.assertEqual(train_splats(representation="2dgs", engine="spirula").path, vulkan_surface.path)
            self.assertEqual(build.call_count, 6)
        with patch("camtrack.nodes.refine_camera.refine_splats", side_effect=lambda solution, *_args, **_opts: dict(solution)) as refine:
            self.evaluate("refine_camera", {"camera": dressed, "splats": training}, context=run)
            with self.assertRaises(ValueError):
                self.evaluate("refine_camera", {"camera": alternate, "splats": training}, context=run)
            refine.assert_called_once()
        self.assertIsInstance(training, Splats)
        self.assertIs(training.camera, dressed)

    def test_sky_matte_keeps_legacy_cache_and_uses_original_frame_indices(self):
        from camtrack.sky_segmentation import SKY_MODEL_ID
        from camtrack.splat_sky import SKY_MASK_REVISION

        self.project.save_solution(self.solution(self.project.tracking_frames()))
        ident = "build_splats"
        graph = (self.ctx.graph.connect("footage", "image", "clip_range", "image")
                 .edit("clip_range", first=2, last=5)
                 .connect("clip_range", "image", "project_camera", "image")
                 .connect("project_camera", "camera", ident, "camera"))
        graph = graph.edit(ident, engine="gsplat")
        context = replace(self.ctx, graph=graph)
        cache = context.node_dir(ident) / "cache"
        off = GraphRunner(context)
        camera = off.evaluate("project_camera", "camera")
        settings = splats.reconstruction_settings()
        previous_key = _stamp(_CACHE_VERSION, "gsplat", splats.GSPLAT_CACHE_VERSION,
                              _solution_key(camera.solution, measured=True), _footage_stamp(camera.clip), settings, [])
        previous = cache / "scene-existing.ply"
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b"PLY fixture")
        write_json(cache / (previous_key + ".json"), {"ply": str(previous), "backend": "gsplat"})
        self.assertEqual(off.evaluate(ident).path, previous)
        disabled = off.evaluate(ident, "sky").sample(2, max_side=32)
        self.assertEqual(disabled.pixels.shape, (18, 32))
        self.assertFalse(disabled.pixels.any())
        self.assertIsNotNone(disabled.note)

        enabled = replace(context, graph=graph.edit(ident, exclude_sky=True))
        with self.assertRaises(ValueError):
            GraphRunner(enabled).evaluate(ident, "sky")

        def train(_solution, _images, directory, **_options):
            masks = directory / "sky"
            masks.mkdir(parents=True)
            ply = directory / "scene.ply"
            ply.write_bytes(b"PLY fixture")
            for index, value in ((2, 255), (4, 0)):
                mask = np.full((9, 16), value, dtype=np.uint8)
                cv2.imencode(".png", mask)[1].tofile(masks / f"{index:06d}.png")
            return {"ply": ply, "backend": "gsplat", "sky_mask_enabled": True, "sky_mask_model": SKY_MODEL_ID,
                    "sky_mask_frames": [2, 4], "sky_masks": masks}

        with patch("camtrack.splats.build_splats", side_effect=train) as build:
            runner = GraphRunner(replace(enabled, execute=True))
            scene = runner.evaluate(ident)
            self.assertEqual(build.call_args.kwargs["sky_cache"], cache / "sky-masks")
            self.assertTrue(build.call_args.kwargs["exclude_sky"])
            stored = GraphRunner(enabled)
            self.assertEqual(stored.evaluate(ident, "splats").path, scene.path)
            mask = stored.evaluate(ident, "sky")
            sample = mask.sample(2, max_side=32)
            self.assertEqual(sample.pixels.shape, (18, 32))
            np.testing.assert_array_equal(sample.pixels, 1.)
            self.assertFalse(mask.sample(4).pixels.any())
            self.assertIsNone(mask.sample(4).note)
            self.assertFalse(mask.sample(1).pixels.any())
            self.assertIsNotNone(mask.sample(1).note)
            self.assertEqual(GraphRunner(context).evaluate(ident).path, previous)
            build.assert_called_once()

        key = _stamp(previous_key, "exclude_sky", SKY_MODEL_ID, SKY_MASK_REVISION)
        record = json.loads((cache / (key + ".json")).read_text(encoding="utf-8"))
        self.assertEqual(record["sky_masks"], Path(scene.info["sky_masks"]).relative_to(self.project.directory).as_posix())
        with patch("camtrack.sky_segmentation.SKY_MODEL_ID", SKY_MODEL_ID + "-changed"), self.assertRaises(ValueError):
            GraphRunner(enabled).evaluate(ident, "sky")
        (Path(scene.info["sky_masks"]) / "000002.png").unlink()
        with self.assertRaises(ValueError):
            GraphRunner(enabled).evaluate(ident, "sky")

    def test_project_sources_read_legacy_edits_only_when_selected(self):
        sample = PointTrack(1, "Legacy point", 8, {1: Sample(14., 11., True)})
        self.project.save_point_tracks([sample])
        legacy_mask = np.full((36, 64), 255, dtype=np.uint8)
        legacy_mask[9, 7] = 0
        self.project.masks_dir.mkdir()
        self.project.save_mask(1, legacy_mask)
        self.project.data["excluded_observations"] = {self.project.frames[1]["file_name"]: [[39, 20]]}
        self.project.save()
        before = (self.project.directory / "project.json").read_bytes()
        inputs = {"image": self.clip}
        self.assertEqual(self.evaluate("tracks", inputs).tracks, ())
        self.assertEqual(self.evaluate("tracks", inputs, source="project").tracks, (sample,))
        blank = self.evaluate("tracking_mask", inputs)
        self.assertEqual(read_tracking_mask(blank, 1)[9, 7], 255)
        keep = self.evaluate("tracking_mask", inputs, source="project", context=replace(self.ctx, execute=True))
        self.assertEqual((read_tracking_mask(keep, 1)[9, 7], read_tracking_mask(keep, 1)[20, 39]), (0, 0))
        self.assertEqual(self.project.load_mask(1)[20, 39], 255)
        self.assertEqual((self.project.directory / "project.json").read_bytes(), before)

    def test_landmark_branches_do_not_overwrite_locally_numbered_tracks(self):
        other = self.ctx.graph.nodes[-1].id
        graph = Graph((*self.ctx.graph.nodes, Node("lift_a", "landmarks", 0, 0),
                       Node("lift_b", "landmarks", 0, 0), Node("lift_again", "landmarks", 0, 0)))
        graph = (graph.connect("tracks", "tracks", "lift_a", "tracks")
                 .connect(other, "tracks", "lift_b", "tracks")
                 .connect("tracks", "tracks", "lift_again", "tracks"))
        ctx = replace(self.ctx, graph=graph)
        track = PointTrack(1, "Reference", 8, {0: Sample(3., 4., True)}, static=True)
        tracks = Tracks(self.clip, (track,))
        camera = Camera(self.clip, self.solution(self.project.tracking_frames()))
        accepted = {1: TrackFit("ok", 3, (1., 2., 3.), ((0, 3., 4., .2),))}
        with patch("camtrack.nodes.landmarks.fit_tracks", return_value=accepted):
            camera = self.evaluate("lift_a", {"camera": camera, "tracks": tracks}, context=ctx)
            camera = self.evaluate("lift_b", {"camera": camera, "tracks": tracks}, context=ctx)
            camera = self.evaluate("lift_again", {"camera": camera, "tracks": tracks}, context=ctx)
        ids = {point["graph_track_source"]: point["id"] for point in camera.solution["points"] if point["id"] < 0}
        self.assertEqual(ids, {"tracks": -1, other: -2})
        observed = [row[0] for row in camera.solution["frames"][0]["observations"]]
        self.assertEqual(sorted(observed), [-2, -1, 1])


if __name__ == "__main__":
    unittest.main()
