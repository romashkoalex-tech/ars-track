"""Write a self-contained After Effects camera import script for a rectified plate."""

from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

from .i18n import Message, tr


def _orientation(rotation):
    # AE's one-node Orientation property applies Rx(x) @ Ry(y) @ Rz(z).
    cos_y = math.hypot(rotation[0, 0], rotation[0, 1])
    y = math.atan2(rotation[0, 2], cos_y)
    if cos_y > 1e-8:
        x = math.atan2(-rotation[1, 2], rotation[2, 2])
        z = math.atan2(-rotation[0, 1], rotation[0, 0])
    else:
        x = math.atan2(rotation[2, 1], rotation[1, 1])
        z = 0.0
    return [math.degrees(angle) for angle in (x, y, z)]


def _reference_points(points, preferred_ids):
    """Include every user anchor, then up to 64 well-observed landmarks in total."""
    ordered = sorted(
        points,
        key=lambda p: (int(p["id"]) not in preferred_ids, -p.get("track_length", 0),
                       p.get("error_px") or 0, int(p["id"])),
    )
    return [p for index, p in enumerate(ordered) if index < 64 or int(p["id"]) in preferred_ids]


def _json(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"))


def _cube_layers(geometry, basis, scale, world_position):
    """Express each object as native 3D shape layers sharing a parent at its pivot."""
    if not geometry:
        return []
    boxes = []
    for cube in geometry["objects"]:
        unit_vertices = np.asarray(cube.get("vertices", geometry["vertices"]), dtype=float)
        matrix = np.asarray(cube["matrix"])
        dimensions = np.linalg.norm(matrix[:3, :3], axis=0)
        rotation = matrix[:3, :3] / dimensions
        local = unit_vertices * (dimensions * scale)
        faces = []
        rectangular = cube.get("kind", "cube") in ("cube", "plane")
        for face in cube.get("faces", geometry["faces"]):
            points = local[list(face)]
            x, side = points[1] - points[0], points[-1] - points[0]
            width = np.linalg.norm(x)
            x = x / width
            normal = np.cross(x, side)
            normal /= np.linalg.norm(normal)
            y = np.cross(normal, x)
            center = points.mean(axis=0)
            shape = {"position": center.tolist(),
                     "orientation": _orientation(np.column_stack((x, y, normal))),
                     "shade": [.56, .71, .86][int(np.argmax(abs(normal)))]}
            if rectangular:
                shape["size"] = [width, np.linalg.norm(side)]
            else:
                shape["vertices"] = ((points - center) @ np.column_stack((x, y))).tolist()
            faces.append(shape)
        boxes.append({"name": cube["name"], "position": world_position(matrix[:3, 3]),
                      "orientation": _orientation(basis @ rotation), "faces": faces})
    return boxes


def write_after_effects(path, *, frames, lenses, image_size, fps, points, start_frame=None,
                        name=None, preferred_point_ids=(), cancel=None, alignment=None, cube_geometry=None):
    """Write the requested JSX into the caller's export staging directory.

    Frame indices and animation keys are local to the selection. start_frame is
    the zero-based plate timeline offset displayed in After Effects. Each lens
    is the centered square-pixel render calibration shared by all DCC exports.
    """
    rate = Fraction(fps)
    width, height = map(int, image_size)
    if not frames or not 1 <= rate <= 999 or len(frames) / rate > 10800:
        raise ValueError(Message("After Effects поддерживает шоты до трёх часов с частотой от 1 до 999 кадр/с."))
    if not (4 <= width <= 30000 and 4 <= height <= 30000):
        raise ValueError(Message("Для After Effects каждая сторона кадра должна быть от 4 до 30 000 пикселей."))

    preferred = {int(point_id) for point_id in (preferred_point_ids or ())}
    references = _reference_points(points, preferred)
    def registered(frame):
        # The exporter can assign a shared lens to an unsolved frame so its
        # plate is still rectified. A camera key needs its own valid pose/lens.
        render_id = frame.get("render_camera_id")
        return (frame.get("world_from_camera") is not None and render_id in lenses
                and str(frame.get("camera_id", render_id)) == str(render_id))

    first_registered = next((frame for frame in frames if registered(frame)), None)
    if first_registered is None:
        raise ValueError(Message("Для After Effects нужна хотя бы одна рассчитанная поза камеры."))
    if alignment is not None:
        # Z-up scene to AE: +X right, +Y into the screen, +Z up. The selected origin stays at zero.
        basis = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        center = offset = np.zeros(3)
        scale = 100.
    else:
        origin_pose = np.asarray(first_registered["world_from_camera"], dtype=float)
        basis = origin_pose[:3, :3].T
        center = origin_pose[:3, 3]
        first_zoom = lenses[first_registered["render_camera_id"]].focal_px
        first_seen = {obs[0] for obs in first_registered.get("observations", [])}
        depth_points = [p for p in points if p["id"] in first_seen] or references
        depths = [float(basis[2] @ (np.asarray(p["xyz"]) - center)) for p in depth_points]
        positive_depths = [depth for depth in depths if math.isfinite(depth) and depth > 0]
        scale = first_zoom / float(np.median(positive_depths)) if positive_depths else 100.0
        offset = np.array([width / 2, height / 2, -first_zoom])

    def world_position(xyz):
        return (offset + scale * (basis @ (np.asarray(xyz) - center))).tolist()

    if start_frame is None:
        start_frame = frames[0].get("plate_index", 0)
    shot = {
        "name": str(name or "Camera track"), "width": width, "height": height,
        "fpsN": rate.numerator, "fpsD": rate.denominator, "startFrame": int(start_frame),
        "plate": frames[0]["undistorted_file"] if all(f.get("undistorted_file") for f in frames) else None,
        "unitsPerMeter": 100 if alignment and alignment.unit else None,
        "gapLabel": tr("Камера не решена"),
        "missingPlate": tr("Не найден первый кадр фона. Поместите папку undistorted рядом с JSX."),
        "wrongDuration": tr("Число PNG в папке undistorted отличается от длительности шота."),
        "cubes": _cube_layers(cube_geometry, basis, scale, world_position),
    }
    # One row per sample keeps the generated script legible, including long shots.
    cameras = []
    for frame in frames:
        if cancel is not None and cancel.is_set():
            raise InterruptedError(Message("Экспорт отменён."))
        if not registered(frame):
            cameras.append("null")
            continue
        pose = np.asarray(frame["world_from_camera"], dtype=float)
        position = world_position(pose[:3, 3])
        rotation = _orientation(basis @ pose[:3, :3])
        zoom = lenses[frame["render_camera_id"]].focal_px
        cameras.append(_json([*position, *rotation, zoom]))
    markers = [
        _json([int(p["id"]), world_position(p["xyz"]), int(p["id"]) in preferred]
              + ([p["name"]] if p.get("name") else []))
        for p in references
    ]
    data = (f"    var shot = {_json(shot)};\n"
            + "    var samples = [\n" + ",\n".join(cameras) + "\n    ];\n"
            + "    var markers = [\n" + ",\n".join(markers) + "\n    ];")
    template = Path(__file__).with_name("after_effects_import.jsx").read_text(encoding="utf-8")
    Path(path).write_text(template.replace("    // SHOT_DATA", data), encoding="utf-8-sig")
