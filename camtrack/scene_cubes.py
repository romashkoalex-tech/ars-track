"""Editable primitives oriented relative to the shared scene axes."""

from dataclasses import dataclass, replace

import numpy as np

from .alignment import METERS_PER_UNIT, rotated_basis
from .i18n import Message


CUBE_VERTICES = np.array([(x, y, z) for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)])
CUBE_EDGES = tuple((a, a ^ bit) for a in range(8) for bit in (1, 2, 4) if a < a ^ bit)
CUBE_FACES = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
              (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))

SHAPE_LABELS = {
    "cube": "Куб {0}", "sphere": "Сфера {0}", "cylinder": "Цилиндр {0}",
    "cone": "Конус {0}", "plane": "Плоскость {0}",
}
SHAPE_NAMES = dict(zip(SHAPE_LABELS, ("Cube", "Sphere", "Cylinder", "Cone", "Plane")))


def _revolved(profile):
    """Build an outward-facing mesh around local Z. Zero-radius rows are single vertices."""
    vertices, rows, faces = [], [], []
    segments = 12
    for radius, z in profile:
        row = tuple(range(len(vertices), len(vertices) + (segments if radius else 1)))
        rows.append(row)
        for i in range(len(row)):
            angle = i * 2 * np.pi / segments
            vertices.append((radius * np.cos(angle), radius * np.sin(angle), z))
    if len(rows[0]) > 1:
        faces.append(rows[0][::-1])
    for lower, upper in zip(rows, rows[1:]):
        for i in range(segments):
            j = (i + 1) % segments
            if len(lower) == 1:
                faces.append((lower[0], upper[j], upper[i]))
            elif len(upper) == 1:
                faces.append((lower[i], lower[j], upper[0]))
            else:
                faces.append((lower[i], lower[j], upper[j], upper[i]))
    if len(rows[-1]) > 1:
        faces.append(rows[-1])
    return np.asarray(vertices), tuple(faces)


SHAPES = {
    "cube": (CUBE_VERTICES, CUBE_FACES),
    "sphere": _revolved([(0., -.5), *((.5 * np.cos(a), .5 * np.sin(a))
                for a in np.linspace(-np.pi / 3, np.pi / 3, 5)), (0., .5)]),
    "cylinder": _revolved(((.5, -.5), (.5, .5))),
    "cone": _revolved(((.5, -.5), (0., .5))),
    "plane": (CUBE_VERTICES[:4] * (1., 1., 0.), ((0, 1, 3, 2),)),
}
SHAPE_EDGES = {
    name: tuple(sorted({tuple(sorted((face[i - 1], current)))
                        for face in faces for i, current in enumerate(face)}))
    for name, (_, faces) in SHAPES.items()
}


def _vector(values):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(Message("Укажите три конечные координаты."))
    return tuple(map(float, vector))


@dataclass(frozen=True)
class SceneCube:
    id: int
    # Centre and edge lengths stay fixed against the footage when the user recalibrates the scene.
    center: tuple
    dimensions: tuple
    rotation_deg: tuple = (0., 0., 0.)
    kind: str = "cube"
    pivot: tuple = (0., 0., 0.)  # In local coordinates, as fractions of the unscaled dimensions.

    def __post_init__(self):
        if type(self.id) is not int or self.id <= 0:
            raise ValueError(Message("Некорректный идентификатор примитива."))
        for key in ("center", "dimensions", "rotation_deg", "pivot"):
            object.__setattr__(self, key, _vector(getattr(self, key)))
        if min(self.dimensions) <= 0:
            raise ValueError(Message("Размеры примитива должны быть положительными."))
        if self.kind not in SHAPES:
            raise ValueError(Message("Неизвестный тип примитива."))

    def record(self):
        return {"id": self.id, "center": self.center, "dimensions": self.dimensions,
                "rotation_deg": self.rotation_deg, "kind": self.kind, "pivot": self.pivot}

    def _linear(self):
        return rotated_basis(np.eye(3), self.rotation_deg).T * self.dimensions

    def _pivot_offset(self, alignment):
        offset = self._linear() @ self.pivot
        return offset @ alignment.basis if alignment else offset

    def display_transform(self, alignment):
        """Position, local XYZ rotation and edge lengths in the user's selected scene unit."""
        unit = METERS_PER_UNIT[alignment.unit] if alignment and alignment.unit else 1.
        pivot = self.center + self._pivot_offset(alignment)
        position = alignment.world_points(pivot) if alignment else pivot
        dimensions = np.asarray(self.dimensions) * (alignment.scale if alignment else 1.)
        return position / unit, self.rotation_deg, dimensions / unit

    def with_display_value(self, kind, axis, value, alignment):
        """Change only the edited component without rounding the other displayed values."""
        if kind == "rotation_deg":
            angles = list(self.rotation_deg)
            angles[axis] = value
            edited = replace(self, rotation_deg=angles)
        else:
            unit = METERS_PER_UNIT[alignment.unit] if alignment and alignment.unit else 1.
            per_tracking_unit = (alignment.scale if alignment else 1.) / unit
            if kind == "center":
                position = self.display_transform(alignment)[0]
                return self.translated(alignment, axis, (value - position[axis]) / per_tracking_unit)
            if kind != "dimensions":
                raise ValueError(Message("Неизвестное преобразование объекта."))
            lengths = list(self.dimensions)
            lengths[axis] = value / per_tracking_unit
            edited = replace(self, dimensions=lengths)
        return replace(edited, center=self.center + self._pivot_offset(alignment) - edited._pivot_offset(alignment))

    def translated(self, alignment, axis, distance):
        direction = alignment.basis[axis] if alignment else np.eye(3)[axis]
        return replace(self, center=np.asarray(self.center) + direction * distance)

    def scene_matrix(self, alignment):
        transform = np.eye(4)
        transform[:3, :3] = self._linear()
        transform[:3, 3] = self.center
        if alignment:
            transform[:3, :3] *= alignment.scale
            transform[:3, 3] = alignment.world_points(self.center)
        transform[:3, 3] += transform[:3, :3] @ self.pivot
        return transform

    def tracking_points(self, alignment):
        """Vertices followed by the pivot and the three world-axis translation handles."""
        basis = alignment.basis if alignment else np.eye(3)
        corners = SHAPES[self.kind][0] @ self._linear().T @ basis + self.center
        pivot = self.center + self._pivot_offset(alignment)
        handles = pivot + basis * self.handle_length
        return np.vstack((corners, pivot, handles))

    @property
    def edges(self):
        return SHAPE_EDGES[self.kind]

    @property
    def handle_length(self):
        return max(self.dimensions) * .85


def load_cubes(state, points):
    if "test_cubes" in state:
        cubes, seen = [], set()
        for record in state["test_cubes"] or ():
            try:
                cube = SceneCube(record["id"], record["center"], record["dimensions"],
                                 record.get("rotation_deg", (0., 0., 0.)),
                                 record.get("kind", "cube"), record.get("pivot", (0., 0., 0.)))
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
            if cube.id not in seen:
                cubes.append(cube)
                seen.add(cube.id)
        return cubes
    # Legacy manifests keyed a cube's edge length by its sparse point ID. Use the
    # saved point position once so subsequent cube edits do not affect the track.
    cubes = []
    for key, length in (state.get("anchors") or {}).items():
        try:
            point = points[int(key)]
            cubes.append(SceneCube(len(cubes) + 1, point["xyz"], (length,) * 3))
        except (TypeError, ValueError, KeyError):
            continue
    return cubes


def export_cubes(cubes, alignment):
    """Pivot-relative geometry and transforms in the exported camera's coordinate system."""
    result = []
    for obj in cubes:
        vertices, faces = SHAPES[obj.kind]
        data = {"id": obj.id, "name": f"{SHAPE_NAMES[obj.kind]} {obj.id}", "kind": obj.kind,
                "matrix": obj.scene_matrix(alignment).tolist(), "pivot": obj.pivot}
        if obj.kind != "cube" or any(obj.pivot):
            data.update(vertices=(vertices - obj.pivot).tolist(), faces=faces)
        result.append(data)
    return result
