"""Reconstruct Mesh publishes a typed, reusable result before any export."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from camtrack.alignment import SceneAlignment
from camtrack.graph_runtime import GraphRunner
from camtrack.graph_types import Camera, Clip, Context, Mesh, Splats
from camtrack.node_api import CAMERA, SPLATS, NodeSpec, NodeType
from camtrack.node_catalog import CATALOG
from camtrack.node_graph import Graph, Node
from camtrack.nodes import reconstruct_mesh
from camtrack.project import ShotProject, write_json


class MeshNodeTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        frames = [dict(index=index, time_seconds=index / 24, file_name=f"{index:06d}.png")
                  for index in range(2)]
        project = ShotProject(self.root, dict(version=1, fps="24/1", image_size=[32, 24], frames=frames))
        clip = Clip(project)
        self.embedded_camera = Camera(clip, {
            "solve_token": "original", "tracking_range": [0, 1],
            "frames": [dict(frame, camera_id=1, world_from_camera=np.eye(4).tolist())
                       for frame in project.tracking_frames()],
            "cameras": {"1": dict(model="PINHOLE", width=32, height=24, params=[24., 24., 16., 12.])},
        })
        self.camera_input = self.embedded_camera
        ply = self.root / "scene.ply"
        ply.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
                        b"property float y\nproperty float z\nend_header\n0 0 1\n")
        write_json(ply.with_suffix(".json"), {"representation": "3dgs"})
        self.splats = Splats(ply, clip, camera=self.embedded_camera)
        source = NodeType("test_mesh_source", NodeSpec("Mesh inputs", outputs=(CAMERA, SPLATS)), self._inputs)
        CATALOG.register(source)
        self.addCleanup(CATALOG.unregister, source.kind)
        graph = Graph((Node("source", source.kind, 0, 0), Node("mesh", "reconstruct_mesh", 200, 0)))
        graph = graph.connect("source", "splats", "mesh", "splats")
        self.context = Context(project, graph)

    def _inputs(self, _context, _node, _inputs):
        return {"camera": self.camera_input, "splats": self.splats}

    @staticmethod
    def _write_mesh(_ctx, node, _camera, _scene, stage, *, mask_sources=None):
        stage.mkdir()
        artifacts = {"mesh": "surface.ply"}
        if node.params["texture_size"]:
            artifacts.update(obj="surface.obj", material="surface.mtl", texture="surface_color.png")
        for filename in artifacts.values():
            (stage / filename).write_bytes(f"Fixture {filename}".encode("ascii"))
        write_json(stage / "mesh.json", {"artifacts": artifacts,
                                         "fusion": {"vertices": 3, "triangles": 1, "voxel_size_tracking": .1}})

    def evaluate(self, graph=None, **options):
        context = replace(self.context, graph=graph if graph is not None else self.context.graph, **options)
        # A new runner proves the result is on disk, even if a preview already displayed it.
        return GraphRunner(context).evaluate("mesh", "mesh")

    def test_typed_output_and_texture_export_reuse_disk_cache(self):
        graph = self.context.graph.edit("mesh", texture_size=1024)
        with patch.object(reconstruct_mesh, "_reconstruct", side_effect=self._write_mesh) as reconstruct:
            with self.assertRaises(ValueError):
                self.evaluate(graph)
            reconstruct.assert_not_called()
            mesh = self.evaluate(graph, execute=True)
            self.assertIsInstance(mesh, Mesh)
            self.assertIs(mesh.camera, self.embedded_camera)
            self.assertEqual(mesh.splats.path, self.splats.path)
            self.assertEqual(mesh.path.name, "surface.ply")
            cached = self.evaluate(graph)
            self.assertEqual((cached.path, cached.info), (mesh.path, mesh.info))
            destination = self.root / "Mesh export"
            exported = reconstruct_mesh.export_mesh(replace(self.context, graph=graph, execute=True,
                                                            destination=destination), cached)
            self.assertEqual(exported, destination)
            files = {"surface.ply", "mesh.json", "surface.obj", "surface.mtl", "surface_color.png"}
            self.assertEqual({item.name for item in exported.iterdir()}, files)
            for filename in files:
                self.assertEqual((exported / filename).read_bytes(), (cached.path.parent / filename).read_bytes())
            reconstruct.assert_called_once()

    def test_spirula_scene_uses_native_mesh_and_open3d_threshold_does_not_change_its_cache(self):
        self.splats = replace(self.splats, info={"backend": "spirula", "representation": "2dgs"})

        def native(_camera, _scene, stage, _settings, artifacts, representation, _progress, _cancel, *, mask_sources=None):
            stage.mkdir()
            (stage / artifacts["mesh"]).write_bytes(b"Spirula fixture")
            return {"renderer": "spirula", "representation": representation,
                    "fusion": {"vertices": 3, "triangles": 1}}

        with (patch("camtrack.spirula_mesh.reconstruct_spirula", side_effect=native) as reconstruct,
              patch.object(reconstruct_mesh, "find_splat_renderer", return_value=None) as open3d):
            mesh = self.evaluate(execute=True)
            self.assertEqual(mesh.info["renderer"], "spirula")
            self.assertEqual(mesh.info["representation"], "2dgs")
            self.assertEqual(self.evaluate(self.context.graph.edit("mesh", min_alpha=.8)).path, mesh.path)
            strong = self.context.graph.edit("mesh", cleanup="strong")
            cleaned = self.evaluate(strong, execute=True)
            self.assertNotEqual(cleaned.path, mesh.path)
            self.assertEqual(self.evaluate(strong).path, cleaned.path)
            self.assertEqual(self.evaluate(strong.edit("mesh", cleanup="off")).path, mesh.path)
            self.assertEqual(reconstruct.call_count, 2)
            open3d.assert_not_called()

    def test_spirula_strong_cache_tracks_masks_and_rejects_changes_during_reconstruction(self):
        masks = self.root / "masks"
        masks.mkdir()
        mask = masks / "000000.png"
        mask.write_bytes(b"first revision")
        camera = replace(self.embedded_camera, solution={**self.embedded_camera.solution,
                                                         "effective_masks_dir": str(masks)})
        self.splats = replace(self.splats, camera=camera, info={"backend": "spirula", "representation": "3dgs"})
        strong = self.context.graph.edit("mesh", cleanup="strong")

        with patch.object(reconstruct_mesh, "_reconstruct", side_effect=self._write_mesh) as reconstruct:
            baseline = self.evaluate(execute=True)
            cleaned = self.evaluate(strong, execute=True)
            mask.write_bytes(b"updated revision")
            self.assertEqual(self.evaluate().path, baseline.path)
            with self.assertRaises(ValueError):
                self.evaluate(strong)
            updated = self.evaluate(strong, execute=True)
            self.assertNotEqual(updated.path, cleaned.path)

            def removed_during_reconstruction(*args, **kwargs):
                self._write_mesh(*args, **kwargs)
                mask.unlink()

            reconstruct.side_effect = removed_during_reconstruction
            with self.assertRaisesRegex(RuntimeError, "(?i)masks|маски"):
                self.evaluate(strong.edit("mesh", texture_size=1024), execute=True)
            cache = self.context.node_dir("mesh") / "cache"
            self.assertEqual(set(cache.rglob("mesh.json")),
                             {result.path.with_name("mesh.json") for result in (baseline, cleaned, updated)})

    def test_changes_to_recipe_scene_camera_and_alignment_invalidate_cache(self):
        graph = self.context.graph
        with patch.object(reconstruct_mesh, "_reconstruct", side_effect=self._write_mesh) as reconstruct:
            mesh = self.evaluate(graph, execute=True)

            def rebuild(previous):
                with self.assertRaises(ValueError):
                    self.evaluate(graph)
                updated = self.evaluate(graph, execute=True)
                self.assertNotEqual(updated.path, previous.path)
                return updated

            graph = graph.edit("mesh", min_alpha=.65)
            mesh = rebuild(mesh)
            ply = self.splats.path
            ply.write_bytes(ply.read_bytes().replace(b"end_header", b"comment updated splat file\nend_header"))
            mesh = rebuild(mesh)
            write_json(ply.with_suffix(".json"), {"representation": "2dgs"})
            mesh = rebuild(mesh)
            self.camera_input = replace(self.embedded_camera, solution={**self.embedded_camera.solution,
                                                                         "solve_token": "alternate"})
            graph = graph.connect("source", "camera", "mesh", "camera")
            mesh = rebuild(mesh)
            self.assertIs(mesh.camera, self.camera_input)
            alignment = SceneAlignment(np.array([1., 0., 0.]), np.eye(3), .5, "m", {}, 1., None)
            self.camera_input = replace(self.camera_input, alignment=alignment)
            mesh = rebuild(mesh)
            self.assertIs(mesh.camera.alignment, alignment)
            self.assertEqual(reconstruct.call_count, 6)

    def test_camera_is_required_and_cancelled_work_does_not_replace_valid_cache(self):
        with patch.object(reconstruct_mesh, "_reconstruct", side_effect=self._write_mesh) as reconstruct:
            splats, self.splats = self.splats, replace(self.splats, camera=None)
            with self.assertRaisesRegex(ValueError, "(?i)camera|камер"):
                self.evaluate(execute=True)
            reconstruct.assert_not_called()
            self.splats = splats
            baseline = self.evaluate(execute=True)
            graph = self.context.graph.edit("mesh", texture_size=1024)

            def cancelled(ctx, *args, **kwargs):
                self._write_mesh(ctx, *args, **kwargs)
                ctx.cancel.set()

            reconstruct.side_effect = cancelled
            with self.assertRaises(InterruptedError):
                self.evaluate(graph, execute=True, cancel=Event())
            with self.assertRaises(ValueError):
                self.evaluate(graph)
            self.assertEqual(self.evaluate().path, baseline.path)
            self.assertTrue(baseline.path.is_file())
            cache = self.context.node_dir("mesh") / "cache"
            self.assertEqual(set(cache.rglob("mesh.json")), {baseline.path.with_name("mesh.json")})
            self.assertEqual(reconstruct.call_count, 2)
