"""Reconstruct a mesh from Spirula splats using a calibrated Vulkan job."""

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from plyfile import PlyData, PlyElement, PlyParseError

from .brush_training import _write_colmap
from .graph_frames import clip_renderer, plate_stream
from .graph_shot import _effective_masks, _file_stamp
from .i18n import Message
from .local_tools import find_spirula
from .mesh_cleanup import clean_faces
from .project import check_cancel, report
from .splat_passes import _prepare_views, _select_solved_views, depth_mask_paths, project_tracking_mask
from .splats import _run_process, _write_png


# Limit additional movement by the camera footprint and local thickness. Leave
# the native colour, boundary and fold guards in effect before UV baking.
_MERGE_LIMITS = {
    "gentle": {"flat_pixels": 1.15, "thin_fraction": .105, "max_edge_pixels": 9.},
    "strong": {"flat_pixels": 1.4, "thin_fraction": .115, "max_edge_pixels": 10.},
}
_MASK_CHANGED = "Маски Camera Solver изменились во время реконструкции. Повторите расчёт."


def _stage_cameras(camera, frames, dataset, max_side, progress, cancel):
    images = dataset / "images"
    images.mkdir(parents=True)
    stream = plate_stream(replace(camera.clip, camera=camera))
    views = []
    for number, frame in enumerate(frames, 1):
        check_cancel(cancel)
        pixels = stream.sample(frame["index"], max_side=max_side, cancel=cancel).pixels
        if pixels.shape[:2] != tuple(reversed(frame["size"])):
            raise ValueError(Message("Размер подготовленного ракурса не совпадает с калибровкой камеры."))
        name = f"{frame['index']:06d}.png"
        _write_png(images / name, pixels)
        views.append({"image": f"images/{name}", "size": frame["size"], "intrinsics": frame["camera_matrix"],
                      "world_to_camera": frame["world_to_camera"]})
        report(progress, Message("Подготовка ракурсов для меша · {0}/{1}", number, len(frames)))
    np.savez(dataset / "initial.npz", xyz=np.empty((0, 3)), rgb=np.empty((0, 3), dtype=np.uint8))
    _write_colmap(dataset, views, cancel)


def _mesh_progress(path, progress):
    previous = -1

    def observe():
        nonlocal previous
        try:
            fraction = float(json.loads(path.read_text(encoding="utf-8"))["work"])
        except (OSError, TypeError, ValueError, KeyError):
            return
        if np.isfinite(fraction):
            count = min(99, max(0, int(fraction * 100)))
            if count > previous:
                previous = count
                report(progress, Message("Spirula · реконструкция меша · {0}/{1}", count, 100))

    return observe


@dataclass(frozen=True)
class _FaceSelection:
    keep: np.ndarray
    corners: np.ndarray


def _mask_sources(camera, indices):
    try:
        return tuple((index, path, _file_stamp(path))
                     for index, path in sorted(depth_mask_paths(camera, indices).items()))
    except FileNotFoundError as exc:
        raise RuntimeError(Message(_MASK_CHANGED)) from exc


def mesh_mask_sources(camera, max_frames):
    if _effective_masks(camera) is None:
        return ()
    optics = clip_renderer(replace(camera.clip, camera=camera))
    selected = _select_solved_views(camera.clip.project, optics, max_frames)
    return _mask_sources(camera, {index for index, _ in selected if optics._lens_at(index) is not None})


def verify_mesh_mask_sources(camera, max_frames, sources):
    if sources != mesh_mask_sources(camera, max_frames):
        raise RuntimeError(Message(_MASK_CHANGED))


def _silhouette_views(camera, frames, cancel, sources=None):
    if sources is None:
        sources = _mask_sources(camera, {frame["index"] for frame in frames})
    if not sources:
        return
    optics = clip_renderer(replace(camera.clip, camera=camera))
    by_index = {frame["index"]: frame for frame in frames}
    for index, path, stamp in sources:
        check_cancel(cancel)
        frame = by_index[index]
        try:
            if _file_stamp(path) != stamp:
                raise RuntimeError(Message(_MASK_CHANGED))
            mask = project_tracking_mask(optics, frame, path)
            if _file_stamp(path) != stamp:
                raise RuntimeError(Message(_MASK_CHANGED))
        except FileNotFoundError as exc:
            raise RuntimeError(Message(_MASK_CHANGED)) from exc
        if mask.any() and not mask.all():
            # Allow small silhouette and reprojection errors in every view.
            margin = max(2, round(.005 * min(frame["size"])))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
            yield frame, cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _copy_ply(source, target, alignment, preset, textured, silhouette_views=()):
    mesh = PlyData.read(str(source), mmap=False)
    vertices, faces = mesh["vertex"].data, mesh["face"].data
    xyz = np.column_stack([vertices[name] for name in ("x", "y", "z")])
    if not len(vertices) or not len(faces):
        raise ValueError(Message("Spirula вернул пустой или повреждённый меш."))
    stats, selection = None, None
    if preset != "off":
        triangles = np.stack(faces["vertex_indices"])
        retained, stats = clean_faces(xyz, triangles, preset, silhouette_views)
        if not len(retained):
            raise ValueError(Message("Spirula вернул пустой или повреждённый меш."))
        original_triangles = triangles[retained]
        if textured and len(retained) != len(faces):
            keep = np.zeros(len(faces), dtype=bool)
            keep[retained] = True
            selection = _FaceSelection(keep, xyz[original_triangles])
        used, compact = np.unique(original_triangles, return_inverse=True)
        vertices, xyz, faces = vertices[used], xyz[used], faces[retained]
        faces["vertex_indices"] = list(compact.reshape(-1, 3).astype(triangles.dtype))
        mesh = PlyData([PlyElement.describe(vertices, "vertex"), PlyElement.describe(faces, "face")],
                       text=mesh.text, byte_order=mesh.byte_order, comments=mesh.comments, obj_info=mesh.obj_info)
    elif not np.isfinite(xyz).all():
        raise ValueError(Message("Spirula вернул пустой или повреждённый меш."))

    if alignment is None and stats is None:
        copyfile(source, target)
    else:
        if alignment is not None:
            for name, values in zip(("x", "y", "z"), alignment.world_points(xyz).T):
                vertices[name] = values
            normal_fields = ("nx", "ny", "nz")
            if all(name in vertices.dtype.names for name in normal_fields):
                normals = np.column_stack([vertices[name] for name in normal_fields]) @ alignment.basis.T
                for name, values in zip(normal_fields, normals.T):
                    vertices[name] = values
        mesh.write(str(target))
    return {"vertices": len(vertices), "triangles": len(faces)}, stats, selection


def _obj_selection(source, selection, cancel):
    """Check face order and compact position, UV and normal indices independently."""
    kinds = ("v", "vt", "vn")
    totals = dict.fromkeys(kinds, 0)
    positions = []
    selected_faces = np.empty((len(selection.corners), 3, 3), dtype=np.int64)
    face_index = output_index = 0
    error = Message("Треугольники PLY и OBJ не совпадают. Экспорт очищенного меша остановлен.")
    with source.open(encoding="utf-8") as stream:
        for line_index, line in enumerate(stream):
            if line_index % 4096 == 0:
                check_cancel(cancel)
            kind, _, data = line.partition(" ")
            if kind in totals:
                totals[kind] += 1
                if kind == "v":
                    positions.append(tuple(map(float, data.split()[:3])))
            elif kind == "f":
                if face_index >= len(selection.keep):
                    raise ValueError(error)
                if selection.keep[face_index]:
                    corners = [tuple(map(int, token.split("/"))) for token in data.split()]
                    if len(corners) != 3 or any(len(corner) != 3 for corner in corners):
                        raise ValueError(error)
                    selected_faces[output_index] = corners
                    output_index += 1
                face_index += 1
    limits = np.asarray([totals[kind] for kind in kinds])
    if (face_index != len(selection.keep) or output_index != len(selected_faces)
            or (selected_faces <= 0).any() or (selected_faces > limits).any()
            or not np.allclose(np.asarray(positions)[selected_faces[..., 0] - 1], selection.corners,
                               rtol=2e-7, atol=6e-7)):
        raise ValueError(error)
    index_maps = {}
    for column, kind in enumerate(kinds):
        used = np.unique(selected_faces[..., column])
        indices = np.zeros(totals[kind] + 1, dtype=np.int32)
        indices[used] = np.arange(1, len(used) + 1)
        index_maps[kind] = indices
        selected_faces[..., column] = indices[selected_faces[..., column]]
    return index_maps, iter(selected_faces)


def _copy_texture(source, stage, artifacts, alignment, cancel, selection):
    target = stage / artifacts["obj"]
    obj = source.with_suffix(".obj")
    if selection is not None:
        index_maps, selected_faces = _obj_selection(obj, selection, cancel)
        offsets = dict.fromkeys(index_maps, 0)
        retained = iter(selection.keep)
    with obj.open(encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line_index, line in enumerate(reader):
            if line_index % 4096 == 0:
                check_cancel(cancel)
            fields = line.split()
            kind = fields[0] if fields else None
            if selection is not None:
                if kind in index_maps:
                    offsets[kind] += 1
                    if not index_maps[kind][offsets[kind]]:
                        continue
                elif kind == "f":
                    if not next(retained):
                        continue
                    line = "f " + " ".join("/".join(map(str, corner)) for corner in next(selected_faces)) + "\n"
            if kind == "mtllib":
                line = f"mtllib {artifacts['material']}\n"
            elif alignment is not None and kind in {"v", "vn"}:
                vector = np.asarray(fields[1:4], dtype=float)
                mapped = alignment.world_points(vector) if kind == "v" else alignment.basis @ vector
                line = " ".join((kind, *(format(value, ".9g") for value in mapped), *fields[4:])) + "\n"
            writer.write(line)
    material = source.with_suffix(".mtl").read_text(encoding="utf-8").splitlines()
    (stage / artifacts["material"]).write_text(
        "\n".join(f"map_Kd {artifacts['texture']}" if line.split()[:1] == ["map_Kd"] else line
                  for line in material) + "\n", encoding="utf-8")
    copyfile(source.with_suffix(".png"), stage / artifacts["texture"])


def reconstruct_spirula(camera, scene, stage: Path, settings, artifacts, representation, progress, cancel,
                        *, mask_sources=None):
    executable = find_spirula()
    if executable is None:
        raise RuntimeError(Message("Spirula не найден. Запустите Setup.ps1 или задайте SPIRULA_EXECUTABLE."))
    frames, _ = _prepare_views(camera, settings["max_side"], settings["max_frames"], cancel)
    alignment = camera.alignment
    scale = alignment.scale if alignment is not None else 1.
    method = "tsdf" if representation == "2dgs" else "opacity"
    textured = bool(settings["texture_size"])
    preset = settings.get("cleanup", "off")
    merge = _MERGE_LIMITS.get(preset)
    voxel = settings["voxel_size"] / scale if method == "tsdf" else 0.
    stage.mkdir()
    with TemporaryDirectory(prefix="mesh-spirula-", dir=stage.parent) as directory:
        work = Path(directory)
        dataset = work / "dataset"
        _stage_cameras(camera, frames, dataset, settings["max_side"], progress, cancel)
        base = work / "native"
        progress_dir = work / "progress"
        progress_dir.mkdir()
        device = os.environ.get("SPIRULA_DEVICE", "").strip() or "auto"
        command = [str(executable), "--lang", "en", "mesh", str(scene.path.resolve()),
                   "--data", str(dataset), "--data-format", "colmap", "--output", str(base),
                   "--device", device, "--method", method, "--progress-dir", str(progress_dir),
                   "--format", "ply,obj" if textured else "ply", "--color", "vertex,texture" if textured else "vertex"]
        if voxel:
            command.extend(("--tsdf-voxel", str(voxel)))
        if textured:
            command.extend(("--texture-size", str(settings["texture_size"])))
        if merge is not None:
            command.extend(("--merge-flat-px", str(merge["flat_pixels"]), "--merge-thin", str(merge["thin_fraction"]),
                            "--merge-max-edge-px", str(merge["max_edge_pixels"])))
        report(progress, Message("Spirula · реконструкция меша · {0}/{1}", 0, 100))
        _run_process(command, work, work / "spirula-mesh.log", cancel,
                     observe=_mesh_progress(progress_dir / "memory.json", progress))
        check_cancel(cancel)
        ply = base.with_name("native_vertexcolor").with_suffix(".ply") if textured else base.with_suffix(".ply")
        try:
            if preset != "off":
                report(progress, Message("Очистка и оптимизация меша…"))
            views = _silhouette_views(camera, frames, cancel, mask_sources) if preset == "strong" else ()
            counts, cleanup, selection = _copy_ply(ply, stage / artifacts["mesh"], alignment, preset, textured, views)
            if cleanup is not None:
                cleanup["native_merge"] = merge
                counts["cleanup"] = cleanup
            if textured:
                _copy_texture(base.with_name("native_textured"), stage, artifacts, alignment, cancel, selection)
        except InterruptedError:
            raise
        except (KeyError, OSError, ValueError, PlyParseError) as error:
            raise RuntimeError(Message("Не удалось прочитать результат реконструкции меша Spirula. {0}", error)) from error
    check_cancel(cancel)
    report(progress, Message("Spirula · реконструкция меша · {0}/{1}", 100, 100))
    return {
        "renderer": "spirula", "representation": representation, "mesh_method": method,
        "depth_source": "spirula_median_moments" if method == "tsdf" else None,
        "voxel_size": settings["voxel_size"] if voxel else None,
        "fusion": {**counts, "voxel_size_tracking": voxel or None},
    }
