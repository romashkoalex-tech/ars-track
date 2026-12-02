"""Persistent offscreen renderer for the Qt viewport (isolated Vulkan runtime)."""

from __future__ import annotations

import json
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import shutil
import sys

import numpy as np


def reply(**values) -> None:
    # Filament also writes startup diagnostics to stdout.
    print("SPLATS_VIEW " + json.dumps(values, ensure_ascii=True), flush=True)


def read_asset(o3d, path: Path, staging: Path | None, *, mesh=False):
    if not path.is_file():
        raise FileNotFoundError("Файл меша не найден." if mesh else "Файл сплат-сцены не найден.")
    native = path
    if staging is not None:
        # Open3D's native reader can fail on characters outside the Windows ANSI code page.
        native = staging / "scene.ply"
        try:
            os.link(path, native)
        except OSError:  # A hard link cannot cross drives.
            shutil.copyfile(path, native)
    previous = Path.cwd()
    try:
        os.chdir(native.parent)
        if mesh:
            geometry = o3d.io.read_triangle_mesh(native.name)
        else:
            if not o3d.io.read_file_geometry_type(native.name) & o3d.io.CONTAINS_GAUSSIAN_SPLATS:
                raise ValueError("В PLY отсутствуют атрибуты Gaussian Splats.")
            geometry = o3d.t.io.read_point_cloud(native.name)
    finally:
        os.chdir(previous)
        if staging is not None:
            native.unlink(missing_ok=True)
    if mesh:
        if geometry.is_empty() or not geometry.has_triangles():
            raise ValueError("Не удалось прочитать меш.")
        faces = np.asarray(geometry.triangles)
        if faces.min() < 0 or faces.max() >= len(geometry.vertices):
            raise ValueError("Некорректная геометрия меша.")
    elif geometry.is_empty():
        raise ValueError("Не удалось прочитать сплат-сцену.")
    return geometry


def mesh_view_bounds(positions):
    sample = positions[::max(1, len(positions) // 16384)]
    bounds = np.percentile(sample, (3, 97), axis=0)
    center = np.median(sample, axis=0)
    distance = np.linalg.norm(sample - center, axis=1)
    median = np.median(distance)
    deviation = np.median(np.abs(distance - median))
    main = sample[distance <= median + 4 * max(deviation, .05 * median)]
    if .8 * len(sample) <= len(main) < len(sample):
        focus = np.percentile(main, (3, 97), axis=0)
        # Keep the wider fit for ordinary elongated geometry. Only refocus when
        # a distant tail would dominate the default orbit around the subject.
        if np.linalg.norm(bounds[1] - bounds[0]) > 1.7 * np.linalg.norm(focus[1] - focus[0]):
            bounds = focus
    return bounds.tolist()


def render_frame(renderer, *, retry_empty=False):
    for _ in range(4 if retry_empty else 1):
        image = np.asarray(renderer.render_to_image())[:, :, :3]
        # Vulkan readback can return a zeroed frame even after a successful draw.
        if not retry_empty or image.any():
            break
    return image


def run(path: Path, buffer_name: str, width: int, height: int, staging: Path | None, *, mesh=False,
        mesh_to_tracking=None) -> None:
    import open3d as o3d

    material = o3d.visualization.rendering.MaterialRecord()
    geometry = read_asset(o3d, path, staging, mesh=mesh)
    original_scale = None
    if mesh:
        if mesh_to_tracking is not None:
            geometry.transform(np.asarray(mesh_to_tracking, dtype=np.float64))
        count = len(geometry.triangles)
        material.shader = "defaultUnlit"
        material.base_color = [1., 1., 1., 1.]
        positions = np.asarray(geometry.vertices)
        if not np.isfinite(positions).all():
            raise ValueError("Некорректная геометрия меша.")
        if geometry.has_vertex_colors():
            colors = np.asarray(geometry.vertex_colors)
            np.clip(colors, 0., 1., out=colors)
        bounds = mesh_view_bounds(positions)
        # The tensor mesh path initializes UV0 even on vertex-colored PLYs.
        geometry = o3d.t.geometry.TriangleMesh.from_legacy(geometry, triangle_dtype=o3d.core.Dtype.Int32)
    else:
        count = len(geometry.point.positions)
        original_scale = geometry.point.scale
        material.shader = "gaussianSplat"
        coeffs = geometry.point.f_rest.shape[1] if "f_rest" in geometry.point else 0
        material.gaussian_splat_sh_degree = min(3, int(np.sqrt(1 + coeffs)) - 1)
        tiles = ((width + 15) // 16) * ((height + 15) // 16)
        material.gaussian_splat_max_tiles_per_splat = tiles
        material.gaussian_splat_avg_tiles_per_splat = max(96, min(tiles, 2_000_000 // count))
        stride = max(1, count // 16384)
        positions = geometry.point.positions.numpy()[::stride]
        radii = 2 * original_scale.numpy()[::stride].max(axis=1, keepdims=True)
        finite = np.isfinite(positions).all(axis=1) & np.isfinite(radii[:, 0])
        positions, radii = positions[finite], radii[finite]
        if not len(positions):
            raise ValueError("В PLY отсутствуют конечные координаты.")
        bounds = [np.percentile(positions - radii, 3, axis=0).tolist(),
                  np.percentile(positions + radii, 97, axis=0).tolist()]
    os.chdir(Path(o3d.__file__).parent)
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height, "resources")
    renderer.scene.show_skybox(False)
    if mesh:
        # Render the PLY's sRGB vertex colors directly and use spatial MSAA.
        # Filament's post-processing introduces frame-dependent dithering.
        renderer.scene.view.set_post_processing(False)
        renderer.scene.view.set_sample_count(4)
    renderer.scene.add_geometry("scene", geometry, material, False)
    scale, background = 1., None
    shared = SharedMemory(name=buffer_name)
    try:
        pixels = np.ndarray((height, width, 3), dtype=np.uint8, buffer=shared.buf)
        reply(event="ready", count=count, bounds=bounds)
        for line in sys.stdin:
            request = json.loads(line)
            gray = request.get("background", 27)
            if gray != background:
                value = gray / 255. if mesh else ((gray / 255 + .055) / 1.055) ** 2.4
                renderer.scene.set_background([value, value, value, 1.])
                background = gray
            factor = float(request["scale"]) if original_scale is not None else 1.
            if abs(scale - factor) > 1e-6:
                # Open3D decodes the logarithmic PLY scales into linear semiaxes.
                renderer.scene.remove_geometry("scene")
                geometry.point.scale = original_scale * factor
                renderer.scene.add_geometry("scene", geometry, material, False)
                scale = factor
            matrix = np.asarray(request["matrix"], dtype=np.float64)
            extrinsic = np.asarray(request["extrinsic"], dtype=np.float64)
            camera = renderer.scene.camera
            if request.get("orthographic"):
                eye = -extrinsic[:3, :3].T @ extrinsic[:3, 3]
                camera.look_at(eye + extrinsic[2, :3], eye, -extrinsic[1, :3])
                fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
                camera.set_projection(o3d.visualization.rendering.Camera.Projection.Ortho,
                                      -cx / fx, (width-cx) / fx, (cy-height) / fy, cy / fy,
                                      request["near"], request["far"])
            else:
                renderer.setup_camera(matrix, extrinsic, width, height)
                camera.set_projection(matrix, request["near"], request["far"], width, height)
            pixels[:] = render_frame(renderer, retry_empty=mesh)
            # The GUI copies the frame before sending the next request.
            reply(event="frame", serial=request["serial"])
    finally:
        shared.close()


if __name__ == "__main__":
    try:
        stage = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
        mesh = len(sys.argv) > 6 and sys.argv[6] == "mesh"
        transform = json.loads(sys.argv[7]) if mesh and len(sys.argv) > 7 else None
        run(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), stage, mesh=mesh,
            mesh_to_tracking=transform)
    except Exception as exc:
        reply(event="error", message=str(exc) or type(exc).__name__)
        raise
