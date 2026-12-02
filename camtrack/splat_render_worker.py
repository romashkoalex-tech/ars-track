"""Run native Open3D Vulkan rendering outside the application process."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import open3d as o3d


def render_batch(manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = manifest.get("errors", {})
    directory = manifest_path.resolve().parent
    scenes = {}
    os.chdir(directory)
    if not o3d.io.read_file_geometry_type("reference.ply") & o3d.io.CONTAINS_GAUSSIAN_SPLATS:
        raise RuntimeError(errors.get("invalid_scene", "Файл не содержит Gaussian Splats."))
    cloud = o3d.t.io.read_point_cloud("reference.ply")
    if cloud.is_empty():
        raise RuntimeError(errors.get("load_failed", "Не удалось загрузить Gaussian Splats."))
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "gaussianSplat"
    rendering = o3d.visualization.rendering
    # Relative filenames also work when the installation lives in a Unicode directory.
    os.chdir(Path(o3d.__file__).parent)
    frames = manifest["frames"]
    for row, frame in enumerate(frames, 1):
        width, height = frame["size"]
        if (width, height) not in scenes:
            renderer = rendering.OffscreenRenderer(width, height, "resources")
            renderer.scene.set_background([0., 0., 0., 1.])
            renderer.scene.show_skybox(False)
            renderer.scene.add_geometry("reference", cloud, material)
            scenes[(width, height)] = renderer
        renderer = scenes[(width, height)]
        matrix = np.asarray(frame["camera_matrix"], dtype=np.float64)
        extrinsic = np.asarray(frame["world_to_camera"], dtype=np.float64)
        renderer.setup_camera(matrix, extrinsic, width, height)
        renderer.scene.camera.set_projection(matrix, frame["near"], frame["far"], width, height)
        rgb = np.asarray(renderer.render_to_image()).copy()
        depth = np.asarray(renderer.render_to_depth_image(z_in_view_space=True)).copy()
        if rgb.shape[:2] != (height, width) or depth.shape != (height, width):
            raise RuntimeError(errors.get("image_size", "Рендерер вернул изображение неожиданного размера."))
        np.savez(directory / f"{frame['index']}.npz", rgb=rgb, depth=depth)
        if row == 1 or row == len(frames) or row % 10 == 0:
            print(f"Open3D · {row} / {len(frames)}", flush=True)


if __name__ == "__main__":
    render_batch(Path(sys.argv[1]))
