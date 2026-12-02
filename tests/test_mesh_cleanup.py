from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from plyfile import PlyData, PlyElement

from camtrack.mesh_cleanup import clean_faces
from camtrack.spirula_mesh import _copy_ply, _copy_texture


SURFACE = [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
DUST = [(2, 2, 1), (2.01, 2, 1), (2, 2.01, 1)]


class CleanupTest(unittest.TestCase):
    def test_tiny_piece_removed_and_substantial_ribbon_retained(self):
        vertices = SURFACE + DUST + [(3, 0, 1), (4, 0, 1), (4, .0001, 1), SURFACE[0]]
        faces = [(0, 1, 2), (0, 2, 3), (2, 1, 10), (0, 1, 1),
                 (0, 1, 100), (4, 5, 6), (7, 8, 9)]
        keep, stats = clean_faces(vertices, faces, "strong")
        np.testing.assert_array_equal(keep, [0, 1, 6])
        self.assertEqual(stats["invalid_or_degenerate"], 2)
        self.assertEqual(stats["duplicate_faces"], 1)
        self.assertEqual(stats["components_before"], 3)
        self.assertEqual(stats["components_after"], 2)

    def test_silhouette_consensus_respects_a_foreground_vote(self):
        vertices = SURFACE[:3] + [(-3, 0, 1), (-2, 0, 1), (-2, 1, 1)] + [(3, 0, 1), (4, 0, 1), (4, 1, 1)]
        faces = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
        frame = {"size": (32, 32), "near": .1, "far": 5., "world_to_camera": np.eye(4),
                 "camera_matrix": [[3., 0., 12.], [0., 3., 12.], [0., 0., 1.]]}
        first = np.zeros((32, 32), dtype=bool)
        first[10:17, 11:17] = True
        second = first.copy()
        second[11:16, 21:24] = True
        third = first.copy()
        keep, stats = clean_faces(vertices, faces, "strong", [(frame, first), (frame, second), (frame, third)])
        np.testing.assert_array_equal(keep, [0, 2])
        self.assertEqual(stats["silhouette_faces"], 1)
        keep, _ = clean_faces(vertices, faces, "strong", [(frame, first)])
        np.testing.assert_array_equal(keep, [0, 1, 2])

    def test_obj_cleanup_remaps_seam_corners_with_the_same_ply_triangles(self):
        triangles = np.asarray([(0, 1, 2), (0, 2, 3), (4, 5, 6)])
        xyz = np.asarray(SURFACE + DUST)
        points = np.array(SURFACE + DUST, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
        faces = np.empty(len(triangles), dtype=[("vertex_indices", "i4", (3,))])
        faces["vertex_indices"] = triangles
        with TemporaryDirectory() as temp:
            stage = Path(temp)
            native = stage / "native"
            PlyData([PlyElement.describe(points, "vertex"), PlyElement.describe(faces, "face")]).write(native.with_suffix(".ply"))
            with native.with_suffix(".obj").open("w") as out:
                out.write("mtllib native.mtl\n")
                for x, y, z in xyz[triangles].reshape(-1, 3):
                    out.write(f"v {x} {y} {z}\n")
                for index in range(9):
                    out.write(f"vt {index / 10} 0\n")
                out.write("vn 0 0 1\n")
                for index in (1, 4, 7):
                    out.write(f"f {index}/{index}/1 {index+1}/{index+1}/1 {index+2}/{index+2}/1\n")
            native.with_suffix(".mtl").write_text("map_Kd native.png\n")
            native.with_suffix(".png").write_bytes(b"original atlas")
            artifacts = dict(mesh="surface.ply", obj="surface.obj", material="surface.mtl", texture="surface_color.png")
            counts, _, selection = _copy_ply(native.with_suffix(".ply"), stage / artifacts["mesh"], None, "strong", True)
            _copy_texture(native, stage, artifacts, None, None, selection)
            self.assertEqual(counts, dict(vertices=4, triangles=2))
            self.assertEqual((stage / artifacts["texture"]).read_bytes(), b"original atlas")
            lines = (stage / artifacts["obj"]).read_text().splitlines()
            self.assertEqual(sum(line.startswith("v ") for line in lines), 6)
            self.assertEqual([line for line in lines if line.startswith("vt ")], [f"vt {i / 10} 0" for i in range(6)])
            self.assertEqual([line for line in lines if line.startswith("f ")], ["f 1/1/1 2/2/1 3/3/1", "f 4/4/1 5/5/1 6/6/1"])
