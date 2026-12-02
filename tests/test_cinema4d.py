import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from camtrack import cinema4d_import as importer
from camtrack.scene_cubes import CUBE_FACES, CUBE_VERTICES, SceneCube, export_cubes
from camtrack.scene_geometry import write_ply


class Cinema4DTest(unittest.TestCase):
    def test_optical_projection_and_world_scale(self):
        angle = .39
        co, si = math.cos(angle), math.sin(angle)
        pose = np.array([[co, -si, 0, .8], [si, co, 0, -1], [0, 0, 1, .3], [0, 0, 0, 1.]])
        origin, right, up, forward = importer.camera_basis(pose, 100)
        point = np.array([.8, -.5, 3.])
        location = importer.xyz_cinema(point, 100) - np.array(origin)
        native = np.array([right, up, forward]) @ location
        optical = pose[:3, :3].T @ (point - pose[:3, 3])
        np.testing.assert_allclose(native, optical * [100, -100, 100])
        self.assertAlmostEqual(np.linalg.det([right, up, forward]), 1.)

    def test_ply_writer_matches_native_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "cloud.ply"
            write_ply(file, [[.25, 3., -4.], [0, 0, 0], [1, 0, 2]],
                      [[27, 128, 250], [0, 1, 2], [255, 0, 0]])
            with file.open("rb") as stream:
                vertices, faces = importer.read_ply_header(stream)
                self.assertEqual((vertices, faces), (3, 0))
                self.assertEqual(list(importer.records(stream, importer.VERTEX, vertices))[0],
                                 (.25, 3., -4., 27, 128, 250))
            file.write_bytes(file.read_bytes()[:-1])
            with file.open("rb") as stream, self.assertRaisesRegex(ValueError, "Incomplete"):
                importer.read_ply_header(stream)

    @unittest.skipUnless(os.environ.get("SPLATS_TEST_C4DPY"), "licensed c4dpy not requested")
    def test_native_camera_cuts_colors_and_animated_plate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "undistorted").mkdir()
            frames = []
            for i in range(5):
                image = f"undistorted/plate_{i:06}.png"
                value = 20 + 52 * i
                cv2.imencode(".png", np.full((24, 32, 3), value, np.uint8))[1].tofile(str(folder / image))
                pose = np.eye(4)
                pose[0, 3] = i * .05
                frames.append(dict(world_from_camera=None if i == 2 else pose.tolist(),
                                   camera_id=None if i == 2 else "1", render_camera_id="1", undistorted_file=image))
            write_ply(folder / "cloud.ply", [[0, 0, 2], [1, 0, 2], [0, 1, 2]],
                      [[23, 190, 87], [255, 0, 0], [0, 0, 255]])
            boxes = [SceneCube(5, (.3, -.7, 2.5), (.3, .5, .9), (25, 41, -29))]
            source = folder / "camera.json"
            source.write_text(json.dumps(dict(
                fps="24000/1001", image_size=[32, 24], frames=frames, tracking_range=[15, 19],
                render_cameras={"1": {"params": [40., 40., 16, 12]}}, axes={"world_scale": "meters"},
                artifacts={"cloud": "cloud.ply"}, test_cubes=dict(
                    vertices=CUBE_VERTICES.tolist(), faces=CUBE_FACES, objects=export_cubes(boxes, None)),
            )), encoding="utf-8")
            probe = folder / "verify.py"
            probe.write_text(_NATIVE_TEST, encoding="utf-8")
            env = dict(os.environ, SPLATS_C4D_SOURCE=str(Path(importer.__file__).resolve()))
            done = subprocess.run([env["SPLATS_TEST_C4DPY"], str(probe)], env=env,
                                  capture_output=True, stdin=subprocess.DEVNULL, timeout=180)
            self.assertEqual(done.returncode, 0, done.stdout.decode(errors="replace") + done.stderr.decode(errors="replace"))
            self.assertIn(b"C4D_TEST_OK", done.stdout)


_NATIVE_TEST = """
import json, math, os, runpy
from pathlib import Path
import c4d

root = Path(__file__).parent
module = runpy.run_path(os.environ["SPLATS_C4D_SOURCE"])
module["export_native"](root / "camera.json", root / "scene.c4d")
doc = c4d.documents.LoadDocument(str(root / "scene.c4d"), c4d.SCENEFILTER_OBJECTS | c4d.SCENEFILTER_MATERIALS)
stage, cloud, cube = doc.SearchObject("Camera cuts"), doc.SearchObject("Scene points"), doc.SearchObject("Cube 5")
assert cloud.GetPointCount() == 3 and abs(cloud.GetPoint(0).y - 200) < .001
color = c4d.VertexColorTag.GetPoint(cloud.GetTag(c4d.Tvertexcolor).GetDataAddressR(), None, None, 0)
assert abs(color.y - module["LINEAR"][190]) < 1e-6
assert cube.GetPolygonCount() == 6 and cube.GetPointCount() == 8
geometry = json.loads((root / "camera.json").read_text(encoding="utf8"))["test_cubes"]
matrix = geometry["objects"][0]["matrix"]
for index, v in enumerate(geometry["vertices"]):
    coords = [sum(row[j] * v[j] for j in range(3)) + row[3] for row in matrix[:3]]
    expected = c4d.Vector(*module["xyz_cinema"](coords, 100))
    assert (cube.GetMg() * cube.GetPoint(index) - expected).GetLength() < .001
for polygon in cube.GetAllPolygons():
    a, b, c, d = [cube.GetPoint(i) for i in (polygon.a, polygon.b, polygon.c, polygon.d)]
    assert (b-a).Cross(d-a).Dot((a+b+c+d) * .25) > 0
cube.SetRenderMode(c4d.MODE_OFF)
rd = doc.GetActiveRenderData()
assert abs(rd[c4d.RDATA_FRAMERATE] - 24000/1001) < 1e-7
previous = -1
for i in range(5):
    t = c4d.BaseTime((15 + i) * 1001, 24000)
    doc.SetTime(t)
    doc.ExecutePasses(None, True, True, True, c4d.BUILDFLAGS_NONE)
    camera = stage[c4d.STAGEOBJECT_CLINK]
    if i == 2:
        assert camera.GetName().startswith("Unsolved") and not camera.GetCTracks()
    else:
        assert abs(camera.GetMg().off.x - 5 * i) < 1e-5
        assert abs(camera[c4d.CAMERAOBJECT_FOV] - 2 * math.atan(16/40)) < 1e-7
    rd[c4d.RDATA_FRAMEFROM], rd[c4d.RDATA_FRAMETO] = t, t
    image = c4d.bitmaps.BaseBitmap()
    image.Init(32, 24, 24)
    assert c4d.documents.RenderDocument(doc, rd.GetDataInstance(), image, c4d.RENDERFLAGS_EXTERNAL) == c4d.RENDERRESULT_OK
    sample = image.GetPixel(16, 12)[0]
    assert sample > previous, (i, sample, previous)
    previous = sample
print("C4D_TEST_OK")
"""
