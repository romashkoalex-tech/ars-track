import itertools
import json
import re
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from camtrack.alignment import AXES, SceneAlignment
from camtrack.exporter import export_shot
from camtrack.scene_cubes import SHAPES, SceneCube, export_cubes
from camtrack.scene_geometry import write_ply
from camtrack.solver import project_points


def read_geometry(path):
    with Path(path).open("rb") as stream:
        header = []
        while header[-1:] != ["end_header"]:
            line = stream.readline()
            if not line:
                raise ValueError("Missing PLY header")
            header.append(line.decode("ascii").strip())
        counts = {s.split()[1]: int(s.split()[2]) for s in header if s.startswith("element ")}
        records = [struct.unpack("<dddBBB", stream.read(27)) for _ in range(counts["vertex"])]
        faces = [struct.unpack("<Biii", stream.read(13)) for _ in range(counts.get("face", 0))]
        if stream.read():
            raise ValueError("Unexpected trailing data")
    return np.array(records)[:, :3], np.array(records)[:, 3:], np.array(faces)


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.points = {i: dict(id=i, xyz=[x * .25, y * .25, 3.], rgb=[(x * 41) % 256, y * 32, i * 3])
                       for i, (x, y) in enumerate(itertools.product(range(7), range(7)))}
        self.camera = dict(model="PINHOLE", width=320, height=200, params=[250, 250, 160, 100])
        pose = np.eye(4)
        pose[:3, 3] = [.1, .3, 0.]
        frame = dict(index=0, file_name="000000.png", camera_id=1, world_from_camera=pose.tolist())
        self.shot = dict(frames=[frame], cameras={"1": self.camera}, image_size=[320, 200],
                         points=list(self.points.values()))
        self.settings = dict(primary_axis="Y", secondary_axis="Z",
                             picks=dict(origin=40, axis_start=0, axis_end=28, second_start=16, second_end=18),
                             distance=234, unit="cm", scale_mode="axis_pair")

    def test_arbitrary_axis_pairs_and_manual_rotation_use_one_world(self):
        for first, second in itertools.permutations(AXES, 2):
            align = SceneAlignment.from_settings(dict(self.settings, primary_axis=first, secondary_axis=second), self.points)
            xyz = align.world_points([p["xyz"] for p in self.points.values()])
            np.testing.assert_allclose(xyz[40], 0)
            np.testing.assert_allclose(xyz[28]-xyz[0], np.eye(3)[AXES.index(first)] * 2.34)
            np.testing.assert_allclose(xyz[18]-xyz[16], np.eye(3)[AXES.index(second)] * 1.17)
            self.assertAlmostEqual(np.linalg.det(align.basis), 1.)
        align = SceneAlignment.from_settings(dict(self.settings, rotation_deg=[19., 37., -15.]), self.points)
        xyz = np.asarray([p["xyz"] for p in self.points.values()])
        pose = self.shot["frames"][0]["world_from_camera"]
        before, _ = project_points(self.camera, pose, xyz)
        after, _ = project_points(self.camera, align.world_pose(pose), align.world_points(xyz))
        np.testing.assert_allclose(after, before, atol=1e-8)
        for settings in (dict(self.settings, secondary_axis="Y"),
                         dict(self.settings, picks=dict(self.settings["picks"], second_end=30))):
            with self.assertRaises(ValueError):
                SceneAlignment.from_settings(settings, self.points)

    def test_arbitrary_coordinates_without_track_ids(self):
        positions = dict(origin=[10., -2., 5.], axis_start=[-7., 1., 3.], axis_end=[-7., 5., 3.])
        settings = dict(coordinates=positions, primary_axis="X", scale_mode="axis_pair", distance=80., unit="cm")
        alignment = SceneAlignment.from_settings(settings, {})
        np.testing.assert_allclose(alignment.world_points(positions["origin"]), 0)
        np.testing.assert_allclose(alignment.world_points(positions["axis_end"]) -
                                   alignment.world_points(positions["axis_start"]), [.8, 0, 0])
        self.assertEqual(alignment.metadata()["reference_coordinates_tracking"], positions)
        self.assertEqual(alignment.metadata()["reference_points"], {})

    def test_colored_cloud_matches_the_calibrated_camera(self):
        align = SceneAlignment.from_settings(self.settings, self.points)
        out = export_shot(self.shot, self.root, self.root / "exports", fps="24", alignment=align,
                          make_fbx=False, make_blend=False, make_cloud=True)
        data = json.loads(Path(out["json"]).read_text(encoding="utf-8"))
        self.assertEqual(data["scene_geometry"]["source"], "tracking_points")
        xyz, colors, faces = read_geometry(out["cloud"])
        expected = np.array([p["xyz"] for p in data["points"]])
        np.testing.assert_allclose(xyz, expected)
        np.testing.assert_array_equal(colors, [p["rgb"] for p in self.points.values()])
        self.assertEqual(faces.size, 0)
        self.assertEqual(set(data["artifacts"]), {"json", "cloud"})

    def test_cube_polygons_and_ae_faces_match_the_scene(self):
        align = SceneAlignment.from_settings(dict(self.settings, rotation_deg=[-12, 15, 37]), self.points)
        cubes = [SceneCube(3, (0., .2, 4.), (.6, .3, .8), (20., -35., 24.)),
                 SceneCube(8, (.1, .5, 3.), (.2, .5, .1))]
        out = export_shot(self.shot, self.root, self.root / "boxes", fps="24", alignment=align,
                          make_fbx=False, make_blend=False, make_ae=True, cubes=export_cubes(cubes, align))
        manifest = json.loads(Path(out["json"]).read_bytes())
        geometry = manifest["test_cubes"]
        self.assertEqual([c["id"] for c in geometry["objects"]], [3, 8])
        obj = Path(out["obj"]).read_text(encoding="utf-8").splitlines()
        names = [line[2:] for line in obj if line.startswith("o ")]
        self.assertEqual(names, ["Cube_3", "Cube_8"])
        vertices = np.array([line[2:].split() for line in obj if line.startswith("v ")], float)
        faces = np.array([line[2:].split() for line in obj if line.startswith("f ")], int) - 1
        self.assertEqual(faces.shape, (12, 4))
        self.assertEqual(vertices.shape, (16, 3))
        script = Path(out["jsx"]).read_text(encoding="utf-8-sig")
        ae_cubes = json.loads(re.search(r"var shot = (.+);", script)[1])["cubes"]
        ae_basis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

        def ae_rotation(degrees):
            a, b, c = np.radians(degrees)
            ca, cb, cc = np.cos([a, b, c])
            sa, sb, sc = np.sin([a, b, c])
            return (np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]]) @ np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])
                    @ np.array([[cc,-sc,0],[sc,cc,0],[0,0,1]]))

        for i, (cube, ae) in enumerate(zip(cubes, ae_cubes, strict=True)):
            corners = align.world_points(cube.tracking_points(align)[:8])
            np.testing.assert_allclose(vertices[8*i:8*i+8], corners, atol=1e-12)
            for indices, ae_face in zip(faces[6*i:6*i+6], ae["faces"], strict=True):
                self.assertTrue(((8*i <= indices) & (indices < 8*i+8)).all())
                face = vertices[indices]
                normal = np.cross(face[1] - face[0], face[3] - face[0])
                self.assertGreater(normal @ (face.mean(axis=0) - corners.mean(axis=0)), 0)
                half = np.array(ae_face["size"]) * .5
                corners2d = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * half
                local = (np.column_stack((corners2d, np.zeros(4))) @ ae_rotation(ae_face["orientation"]).T
                         + ae_face["position"])
                actual = local @ ae_rotation(ae["orientation"]).T + ae["position"]
                np.testing.assert_allclose(actual, face @ ae_basis.T * 100, atol=1e-8)

    def test_cinema4d_only_has_rectified_lenses_and_movable_script(self):
        with patch("camtrack.exporter.installed_engines", return_value=[]):
            out = export_shot(self.shot, self.root, self.root / "c4d", fps="24000/1001",
                              make_fbx=False, make_blend=False, make_c4d=True)
        data = json.loads(Path(out["json"]).read_text(encoding="utf-8"))
        self.assertEqual(data["frames"][0]["render_camera_id"], "1")
        self.assertAlmostEqual(data["render_cameras"]["1"]["params"][0], 250.)
        self.assertTrue(Path(out["cinema4d"]).is_file())

    def test_mixed_primitives_keep_the_local_pivot_in_scene_space(self):
        align = SceneAlignment.from_settings(dict(self.settings, rotation_deg=[21, -13, 8]), self.points)
        result, points = [], []
        for ident, kind in enumerate(SHAPES, 1):
            obj = SceneCube(ident, (ident, .2, 4.), (.8, .6, .7), kind=kind, pivot=(.1, -.17, -.5))
            original = obj.scene_matrix(align)[:3, 3]
            obj = obj.with_display_value("rotation_deg", 0, 33, align)
            obj = obj.with_display_value("dimensions", 1, 300, align)
            np.testing.assert_allclose(obj.scene_matrix(align)[:3, 3], original)
            result.append(obj)
            points.extend(align.world_points(obj.tracking_points(align)[:-4]))
        out = export_shot(self.shot, self.root, self.root / "primitives", fps="24", alignment=align,
                          make_fbx=False, make_blend=False, make_ae=True, cubes=export_cubes(result, align))
        lines = Path(out["obj"]).read_text().splitlines()
        self.assertEqual(sum(line.startswith("o ") for line in lines), len(SHAPES))
        actual = np.array([line.split()[1:] for line in lines if line.startswith("v ")], float)
        np.testing.assert_allclose(actual, points, atol=1e-12)
        faces = [list(map(int, line.split()[1:])) for line in lines if line.startswith("f ")]
        self.assertEqual(len(faces), sum(len(shape[1]) for shape in SHAPES.values()))
        self.assertLessEqual(max(max(face) for face in faces), len(points))

    def test_invalid_cloud_not_written(self):
        path = self.root / "invalid.ply"
        with self.assertRaises(ValueError):
            write_ply(path, [[0, 0, float("nan")]], [[255, 0, 0]])
        self.assertFalse(path.exists())
