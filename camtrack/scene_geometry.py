"""Scene geometry in the same coordinate system as the exported camera."""

from pathlib import Path
import os
import shutil

import numpy as np

from .i18n import Message
from .splat_refine import find_splat_renderer


def write_ply(path, xyz, rgb):
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    rgb = np.asarray(rgb).reshape(-1, 3)
    if not len(xyz) or not np.isfinite(xyz).all() or rgb.shape != xyz.shape or not np.isfinite(rgb).all():
        raise ValueError(Message("Нет корректного цветного облака для экспорта."))
    fields = [("xyz", "<f8", (3,)), ("rgb", "u1", (3,))]
    vertices = np.empty(len(xyz), dtype=fields)
    vertices["xyz"], vertices["rgb"] = xyz, np.clip(np.rint(rgb), 0, 255)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}",
              *(f"property double {s}" for s in ("x", "y", "z")),
              *(f"property uchar {s}" for s in ("red", "green", "blue"))]
    with path.open("wb") as stream:
        stream.write(("\n".join([*header, "end_header", ""])).encode("ascii"))
        vertices.tofile(stream)


def export_cloud(solution, destination, work, *, splats, alignment, run_process, cancel):
    if splats:
        python = find_splat_renderer()
        if python is None:
            raise RuntimeError(Message("Для обработки геометрии требуется Open3D."))
        directory = work / "geometry"
        directory.mkdir()
        ply = directory / "gaussians.ply"
        try:
            os.link(splats, ply)
        except OSError:
            shutil.copyfile(splats, ply)
        run_process([str(python), "-I", "-X", "utf8", str(Path(__file__).with_name("splat_cloud_worker.py")),
                     str(directory)], directory / "worker.log", cancel, label=Message("Экспорт цветного облака"))
        with np.load(directory / "result.npz") as result:
            xyz, rgb = result["xyz"], result["rgb"]
    else:
        points = solution.get("points", [])
        xyz = np.asarray([p["xyz"] for p in points], dtype=float).reshape(-1, 3)
        rgb = np.asarray([p.get("rgb", (190, 190, 190)) for p in points]).reshape(-1, 3)
    write_ply(destination, alignment.world_points(xyz) if alignment else xyz, rgb)
    return {"source": "gaussian_centers" if splats else "tracking_points", "source_points": len(xyz)}


def write_cube_obj(path, geometry, metric=False):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("# Right-handed scene coordinates, Z-up; units: " + ("meters" if metric else "arbitrary") + "\n")
        first = 1
        for cube in geometry["objects"]:
            vertices = np.asarray(cube.get("vertices", geometry["vertices"]))
            faces = cube.get("faces", geometry["faces"])
            transform = np.asarray(cube["matrix"])
            positions = vertices @ transform[:3, :3].T + transform[:3, 3]
            name = cube["name"].replace(" ", "_")
            stream.write(f"o {name}\n")
            for x, y, z in positions:
                stream.write(f"v {x:.17g} {y:.17g} {z:.17g}\n")
            for face in faces:
                stream.write("f " + " ".join(str(first + i) for i in face) + "\n")
            first += len(vertices)
