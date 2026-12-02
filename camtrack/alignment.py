"""A shot's user-defined, right-handed coordinate frame in the original tracking space."""

from dataclasses import dataclass, field
import math

import numpy as np

from .i18n import Message


METERS_PER_UNIT = {"mm": 0.001, "cm": 0.01, "m": 1.0}
AXES = ("X", "Y", "Z")


def rotated_basis(basis, degrees):
    """Rotate the axes around the calibrated X, then Y, then Z, keeping the origin fixed."""
    angles = np.asarray(degrees, dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError(Message("Введите три конечных угла поворота."))
    x, y, z = np.radians(angles)
    cx, cy, cz = np.cos((x, y, z))
    sx, sy, sz = np.sin((x, y, z))
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (rz @ ry @ rx).T @ basis


def basis_from_pairs(primary, first, secondary, second):
    if primary not in AXES or (secondary is not None and (secondary not in AXES or secondary == primary)):
        raise ValueError(Message("Для двух направлений выберите разные оси."))
    i = AXES.index(primary)
    j = AXES.index(secondary) if secondary else (2 if i != 2 else 0)
    x = first / np.linalg.norm(first)
    if second is None:
        second = np.eye(3)[j]
        if abs(x @ second) > .999:
            second = np.eye(3)[int(np.argmin(np.abs(x)))]
    normal = np.cross(x, second / np.linalg.norm(second))
    norm = np.linalg.norm(normal)
    if norm < .01:
        raise ValueError(Message("Направления почти параллельны. Выберите другую вторую пару."))
    normal /= norm
    basis = np.empty((3, 3))
    basis[i], basis[j] = x, np.cross(normal, x)
    basis[3 - i - j] = normal if (i + 1) % 3 == j else -normal
    return basis


@dataclass
class SceneAlignment:
    origin: np.ndarray
    basis: np.ndarray  # Rows are the new unit axes expressed in tracking space.
    scale: float       # Output units per tracking unit.
    unit: str | None   # The user's display unit. Metric output coordinates are always metres.
    picks: dict
    axis_length: float  # Display length of each guide in tracking units.
    segment: np.ndarray | None
    coordinates: dict = field(default_factory=dict)

    @classmethod
    def from_settings(cls, settings: dict, points: dict):
        def position(role):
            track = points.get(picks.get(role))
            xyz = coordinates.get(role, track.get("xyz") if track is not None else None)
            if xyz is None:
                raise ValueError(Message("Для выбранного способа привязки укажите все опорные точки."))
            value = np.asarray(xyz, dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(Message("У опорной точки нет конечных 3D-координат."))
            return value

        def length(vector):
            size = float(np.linalg.norm(vector))
            if not math.isfinite(size) or size <= 1e-12:
                raise ValueError(Message("Опорные точки совпадают. Выберите разные точки сцены."))
            return size

        picks = dict(settings.get("picks", {}))
        coordinates = dict(settings.get("coordinates", {}))
        mode = settings.get("scale_mode", "none")
        if mode not in ("none", "origin_x", "custom", "axis_pair"):
            raise ValueError(Message("Неизвестный способ задания масштаба."))
        if mode != "custom":
            picks.pop("a", None)
            picks.pop("b", None)
            coordinates.pop("a", None)
            coordinates.pop("b", None)
        roles = picks.keys() | coordinates.keys()
        degrees = settings.get("rotation_deg", (0., 0., 0.))
        if not roles and mode == "none" and not np.any(degrees):
            raise ValueError(Message("Выберите начало координат или пару точек для масштаба."))
        origin = position("origin") if "origin" in roles else np.zeros(3)
        basis = np.eye(3)
        reference_length = None
        primary = settings.get("primary_axis")
        if primary is not None:
            first = position("axis_end") - position("axis_start")
            reference_length = length(first)
            secondary = settings.get("secondary_axis")
            second = None
            if secondary:
                second = position("second_end") - position("second_start")
                length(second)
            basis = basis_from_pairs(primary, first, secondary, second)
        elif "x" in roles or "y" in roles:
            origin = position("origin")
            along_x = position("x") - origin
            reference_length = length(along_x)
            x = along_x / reference_length
            if "y" in roles:
                toward_y = position("y") - origin
                cross = np.cross(x, toward_y / length(toward_y))
                sine = float(np.linalg.norm(cross))
                if sine < 0.01:
                    raise ValueError(Message("Три точки почти на одной прямой. Выберите точку +Y дальше от оси X."))
                z = cross / sine
            else:
                up = np.array([0., 0., 1.] if abs(x[2]) < .999 else [0., 1., 0.])
                z = up - np.dot(up, x) * x
                z /= np.linalg.norm(z)
            basis = np.array((x, np.cross(z, x), z))
        basis = rotated_basis(basis, degrees)
        unit, scale, segment = None, 1., None
        if mode != "none":
            unit = settings.get("unit")
            distance = settings.get("distance")
            if (unit not in METERS_PER_UNIT or not isinstance(distance, (int, float))
                    or not math.isfinite(distance) or distance <= 0):
                raise ValueError(Message("Введите положительное расстояние и выберите единицы."))
            start, end = {"origin_x": ("origin", "x"), "custom": ("a", "b"),
                          "axis_pair": ("axis_start", "axis_end")}[mode]
            segment = np.array([position(start), position(end)])
            reference_length = length(segment[1] - segment[0])
            scale = distance * METERS_PER_UNIT[unit] / reference_length
        if reference_length is None:
            # With only an origin, size the guides to the central part of the cloud.
            sample = np.array([p["xyz"] for p in list(points.values())[::max(1, len(points) // 512)]]).reshape(-1, 3)
            sample = sample[np.isfinite(sample).all(axis=1)]
            if len(sample):
                extent = np.percentile(sample, 75, axis=0) - np.percentile(sample, 25, axis=0)
                reference_length = max(float(np.linalg.norm(extent)), 1e-6)
            else:
                reference_length = 1.
        return cls(origin, basis, scale, unit, picks, reference_length * .4, segment, coordinates)

    def world_points(self, xyz) -> np.ndarray:
        return (np.asarray(xyz, dtype=float) - self.origin) @ self.basis.T * self.scale

    def world_pose(self, pose) -> list:
        result = np.array(pose, dtype=float, copy=True)
        result[:3, :3] = self.basis @ result[:3, :3]
        result[:3, 3] = self.world_points(result[:3, 3])
        return result.tolist()

    def guide_points(self) -> np.ndarray:
        return np.vstack((self.origin, self.origin + self.axis_length * self.basis))

    def metadata(self) -> dict:
        transform = np.eye(4)
        transform[:3, :3] = self.scale * self.basis
        transform[:3, 3] = self.world_points(np.zeros(3))
        return {"tracking_to_scene": transform.tolist(), "world_unit": "m" if self.unit else "arbitrary",
                "display_unit": self.unit, "reference_points": dict(self.picks), "handedness": "right",
                **({"reference_coordinates_tracking": self.coordinates} if self.coordinates else {})}
