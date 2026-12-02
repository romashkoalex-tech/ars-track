"""CPU reconstruction in the same isolated runtime as the Open3D viewer."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

from .i18n import Message
from .mesh_cleanup import boundary_segments, clean_faces
from .worker_messages import run_worker


_BLOCK_RESOLUTION = 8
_BLOCK_LIMIT = 120_000
_TRUNCATION = 4.
_MIN_WEIGHT = 1.  # Open3D's strict threshold requires two observations.


def _valid_depth(depth, alpha, frame, min_alpha):
    return (np.isfinite(depth) & (depth > frame["near"]) & (depth < frame["far"])
            & np.isfinite(alpha) & (alpha >= min_alpha))


def _sample_spacing(directory, frames, min_alpha):
    footprints = []
    for frame in frames:
        with np.load(directory / f"{frame['index']}.npz", allow_pickle=False) as data:
            z = data["depth"][::8, ::8]
            valid = _valid_depth(z, data["alpha"][::8, ::8], frame, min_alpha)
            if valid.any():
                matrix = frame["camera_matrix"]
                focal = min(matrix[0][0], matrix[1][1])
                footprints.append(float(np.median(z[valid]) / focal))
    if not footprints:
        raise RuntimeError(Message("В ракурсах нет глубины с заданным покрытием для реконструкции меша."))
    return 2.5 * float(np.median(footprints))


def _filter_observation(depth, alpha, normal, frame, voxel_size, min_alpha):
    reliable = _valid_depth(depth, alpha, frame, min_alpha)
    valid = reliable.copy()
    # Suppress Z jumps which could otherwise build skirts between distinct surfaces.
    with np.errstate(invalid="ignore"):
        for axis in (0, 1):
            z = np.moveaxis(depth, axis, 0)
            v = np.moveaxis(reliable, axis, 0)
            threshold = np.maximum(3 * voxel_size, .035 * np.minimum(z[1:], z[:-1]))
            edges = v[1:] & v[:-1] & (np.abs(z[1:] - z[:-1]) > threshold)
            mask = np.moveaxis(valid, axis, 0)
            mask[1:] &= ~edges
            mask[:-1] &= ~edges
    if normal is not None:
        # A nearly edge-on surfel is unreliable for fusing depth along that ray.
        matrix = np.asarray(frame["camera_matrix"], dtype=np.float32)
        rotation = np.asarray(frame["world_to_camera"], dtype=np.float32)[:3, :3]
        xs = (np.arange(depth.shape[1], dtype=np.float32) - matrix[0, 2]) / matrix[0, 0]
        ys = (np.arange(depth.shape[0], dtype=np.float32) - matrix[1, 2]) / matrix[1, 1]
        camera_normal = normal @ rotation.T
        dot = camera_normal[..., 0] * xs + camera_normal[..., 1] * ys[:, None] + camera_normal[..., 2]
        norm = np.linalg.norm(camera_normal, axis=-1)
        ray_length = np.sqrt(1 + xs**2 + ys[:, None]**2)
        valid &= (norm < .25) | (np.abs(dot) >= .15 * ray_length * norm)
    return np.where(valid, depth, 0).astype(np.float32, copy=False)


def _integrate(request, voxel_size):
    frames = request["frames"]
    directory = Path(request["sequence"])
    use_normals = request["normal_source"] == "2dgs"
    core = o3d.core
    volume = o3d.t.geometry.VoxelBlockGrid(["tsdf", "weight", "color"], [core.float32] * 3, [[1], [1], [3]],
                                           voxel_size, _BLOCK_RESOLUTION, 2048)
    integrated = []
    for row, frame in enumerate(frames, 1):
        index = frame["index"]
        with np.load(directory / f"{index}.npz", allow_pickle=False) as data:
            depth = _filter_observation(data["depth"], data["alpha"], data["normal"] if use_normals else None,
                                        frame, voxel_size, request["min_alpha"])
            if np.count_nonzero(depth) < 32:
                continue
            rgb = data["rgb"].astype(np.float32) / 255
        color = o3d.t.geometry.Image(rgb)
        image = o3d.t.geometry.Image(depth)
        intrinsic = core.Tensor(frame["camera_matrix"], dtype=core.float64)
        extrinsic = core.Tensor(frame["world_to_camera"], dtype=core.float64)
        # The native grid accepts metric or tracking-unit float depth with scale 1.
        blocks = volume.compute_unique_block_coordinates(image, intrinsic, extrinsic, 1., frame["far"], _TRUNCATION)
        if not len(blocks):
            continue
        table = volume.hashmap()
        if table.size() + len(blocks) > _BLOCK_LIMIT:
            _, active = table.find(blocks)
            if table.size() + int((~active.numpy()).sum()) > _BLOCK_LIMIT:
                raise MemoryError
        volume.integrate(blocks, image, color, intrinsic, intrinsic, extrinsic, 1., frame["far"], _TRUNCATION)
        integrated.append(index)
        if row == 1 or row == len(frames) or row % 5 == 0:
            print(f"Open3D · TSDF {row}/{len(frames)}", flush=True)
    if len(integrated) < 2:
        raise RuntimeError(Message("Для реконструкции меша нужны хотя бы два ракурса с надёжной глубиной."))
    mesh = volume.extract_triangle_mesh(weight_threshold=_MIN_WEIGHT).to_legacy()
    return mesh, integrated


def _within_boundary(source, target, tolerance):
    if not len(source) or not len(target):
        return len(source) == len(target)
    direction = target[:, 1] - target[:, 0]
    lengths = np.einsum("ij,ij->i", direction, direction)
    midpoints = target.mean(axis=1)
    search = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(midpoints))
    search.knn_index()
    for samples in np.array_split(source, max(1, (len(source) + 4095) // 4096)):
        # Check both endpoints and the middle of each edge against nearby edges.
        samples = np.concatenate((samples.reshape(-1, 3), samples.mean(axis=1)))
        indices, _ = search.knn_search(o3d.core.Tensor(samples), min(16, len(target)))
        nearby = indices.numpy()
        offset = samples[:, None] - target[nearby, 0]
        along = np.einsum("nki,nki->nk", offset, direction[nearby]) / np.maximum(lengths[nearby], 1e-30)
        residual = offset - np.clip(along, 0, 1)[..., None] * direction[nearby]
        if (np.min(np.einsum("nki,nki->nk", residual, residual), axis=1) > tolerance**2).any():
            return False
    return True


def _simplify_surface(mesh, preset, voxel_size):
    fraction, displacement, area_tolerance = (.88, .22, .015) if preset == "gentle" else (.74, .38, .025)
    count = len(mesh.triangles)
    if count < 64:
        return mesh
    # QEM runs in tracking coordinates, so the same recipe works at any shot scale.
    tolerance = displacement * voxel_size
    candidate = mesh.simplify_quadric_decimation(int(count * fraction), maximum_error=(.08 * voxel_size)**2,
                                                 boundary_weight=1e6)
    # Collapses can disconnect tiny numerical slivers. Apply the same fragment
    # rule before verifying that the significant topology and boundaries survived.
    retained, _ = clean_faces(np.asarray(candidate.vertices), np.asarray(candidate.triangles), preset)
    remove = np.ones(len(candidate.triangles), dtype=bool)
    remove[retained] = False
    candidate.remove_triangles_by_mask(remove)
    candidate.remove_unreferenced_vertices()
    if (not candidate.has_vertex_colors() or not 0 < len(candidate.triangles) < count
            or not candidate.is_edge_manifold(allow_boundary_edges=True)
            or abs(candidate.get_surface_area() / mesh.get_surface_area() - 1) > area_tolerance):
        return mesh
    if len(candidate.cluster_connected_triangles()[1]) != len(mesh.cluster_connected_triangles()[1]):
        return mesh
    # TSDF can leave pinholes smaller than its own sampling interval. Check
    # the boundary curves at or above that interval, in both directions.
    original = boundary_segments(np.asarray(mesh.vertices), np.asarray(mesh.triangles), min_perimeter=voxel_size)
    reduced = boundary_segments(np.asarray(candidate.vertices), np.asarray(candidate.triangles), min_perimeter=voxel_size)
    if not (_within_boundary(original, reduced, tolerance) and _within_boundary(reduced, original, tolerance)):
        return mesh
    return candidate


def _clean_surface(mesh, preset, voxel_size):
    mesh.remove_duplicated_vertices()
    cleanup = None
    if preset == "off":
        mesh.remove_duplicated_triangles()
        mesh.remove_degenerate_triangles()
        mesh.remove_non_manifold_edges()
        if len(mesh.triangles):
            label, counts, _ = mesh.cluster_connected_triangles()
            counts = np.asarray(counts)
            threshold = min(counts.max(), max(12, min(200, len(mesh.triangles) // 4096)))
            mesh.remove_triangles_by_mask(counts[np.asarray(label)] < threshold)
            mesh.remove_unreferenced_vertices()
    else:
        original_count = len(mesh.triangles)
        retained, cleanup = clean_faces(np.asarray(mesh.vertices), np.asarray(mesh.triangles), preset)
        remove = np.ones(original_count, dtype=bool)
        remove[retained] = False
        mesh.remove_triangles_by_mask(remove)
        mesh.remove_non_manifold_edges()
        mesh.remove_unreferenced_vertices()
        before_simplification = len(mesh.triangles)
        cleanup["nonmanifold_faces"] = len(retained) - before_simplification
        if before_simplification:
            candidate = _simplify_surface(mesh, preset, voxel_size)
            if candidate is mesh and preset == "strong":
                candidate = _simplify_surface(mesh, "gentle", voxel_size)
            mesh = candidate
        cleanup["simplified_faces"] = before_simplification - len(mesh.triangles)
        cleanup["triangles_after"] = len(mesh.triangles)
        cleanup["components_after"] = len(mesh.cluster_connected_triangles()[1]) if mesh.has_triangles() else 0
    if mesh.is_empty() or not mesh.has_triangles() or not mesh.has_vertex_colors():
        raise RuntimeError(Message("В ракурсах не нашлось общей поверхности. Увеличьте размер вокселя или проверьте сплат-сцену."))
    return mesh, cleanup


def _write_textured_obj(mesh, size):
    print(f"Open3D · UV {size} px", flush=True)
    faces = np.asarray(mesh.triangles)
    tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    try:
        _, charts, _ = tensor_mesh.compute_uvatlas(
            size=size, gutter=4., max_stretch=.28, parallel_partitions=min(8, (len(faces) + 29999) // 30000), nthreads=4,
        )
        texture = tensor_mesh.bake_vertex_attr_textures(size, {"colors"}, margin=2., update_material=False)["colors"].numpy()
        uvs = tensor_mesh.triangle["texture_uvs"].numpy().reshape(-1, 2)
    except (RuntimeError, IndexError, KeyError) as exc:
        raise RuntimeError(Message("Open3D не удалось построить UV-развёртку меша. Увеличьте размер вокселя или отключите текстуру OBJ.")) from exc
    if charts <= 0 or not np.isfinite(uvs).all() or not np.isfinite(texture).all():
        raise RuntimeError(Message("Open3D не удалось построить UV-развёртку меша. Увеличьте размер вокселя или отключите текстуру OBJ."))
    rgb = np.rint(np.clip(texture, 0, 1) * 255).astype(np.uint8)
    if not o3d.io.write_image("surface_color.png", o3d.geometry.Image(np.ascontiguousarray(rgb))):
        raise RuntimeError(Message("Не удалось сохранить изображение: {0}", "surface_color.png"))
    Path("surface.mtl").write_text("newmtl surface\nKd 1 1 1\nillum 1\nmap_Kd surface_color.png\n", encoding="ascii")
    with Path("surface.obj").open("w", encoding="ascii", newline="\n") as obj:
        obj.write("mtllib surface.mtl\no surface\n")
        np.savetxt(obj, np.asarray(mesh.vertices), fmt="v %.10g %.10g %.10g")
        np.savetxt(obj, np.asarray(mesh.vertex_normals), fmt="vn %.8g %.8g %.8g")
        np.savetxt(obj, uvs, fmt="vt %.9g %.9g")
        obj.write("usemtl surface\ns 1\n")
        obj_indices = np.empty((len(faces), 3, 3), dtype=np.int32)
        obj_indices[..., 0] = obj_indices[..., 2] = faces + 1
        obj_indices[..., 1] = np.arange(1, len(uvs) + 1, dtype=np.int32).reshape(-1, 3)
        np.savetxt(obj, obj_indices.reshape(-1, 9), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
    return {"method": "fused_vertex_colors", "size": size, "uv_charts": charts, "color_space": "sRGB"}


def reconstruct(request_path):
    request = json.loads(request_path.read_text(encoding="utf-8"))
    frames = request["frames"]
    if len(frames) < 2:
        raise RuntimeError(Message("Для реконструкции меша нужны хотя бы два ракурса с надёжной глубиной."))
    voxel_size = request["voxel_size"] or _sample_spacing(Path(request["sequence"]), frames, request["min_alpha"])
    for attempt in range(3):
        try:
            mesh, integrated = _integrate(request, voxel_size)
            break
        except MemoryError as exc:
            if request["voxel_size"] or attempt == 2:
                raise RuntimeError(Message("Сетка TSDF слишком велика. Увеличьте размер вокселя.")) from exc
            voxel_size *= 2
    mesh, cleanup = _clean_surface(mesh, request.get("cleanup", "off"), voxel_size)
    if request["tracking_to_scene"] is not None:
        mesh.transform(np.asarray(request["tracking_to_scene"], dtype=np.float64))
    mesh.compute_vertex_normals()
    # Native Open3D file writers use narrow filenames on Windows.
    os.chdir(request["output"])
    if not o3d.io.write_triangle_mesh("surface.ply", mesh, write_triangle_uvs=False):
        raise RuntimeError(Message("Не удалось сохранить меш в файле PLY."))
    texture = _write_textured_obj(mesh, request["texture_size"]) if request["texture_size"] else None
    result = {
        "method": "tsdf", "voxel_size_tracking": voxel_size, "truncation_voxels": _TRUNCATION,
        "minimum_observations": int(_MIN_WEIGHT) + 1, "integrated_plate_indices": integrated,
        "vertices": len(mesh.vertices), "triangles": len(mesh.triangles), "texture": texture,
    }
    if cleanup is not None:
        result["cleanup"] = cleanup
    Path(request["result"]).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    run_worker(reconstruct, Path(sys.argv[1]))
