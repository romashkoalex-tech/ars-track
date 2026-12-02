"""Shape-based cleanup shared by the mesh reconstruction engines."""

import numpy as np


# Bounds relative to the dominant surface: area fraction and diagonal fraction.
_FRAGMENTS = {"gentle": (.0015, .06), "strong": (.006, .12)}


def _ordered_edges(triangles):
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges = edges[order]
    shared = np.all(edges[:-1] == edges[1:], axis=1)
    return edges, order // 3, shared


def boundary_segments(points, triangles, min_perimeter=0.):
    edges, _, shared = _ordered_edges(triangles)
    boundary = np.ones(len(edges), dtype=bool)
    boundary[:-1] &= ~shared
    boundary[1:] &= ~shared
    edges = edges[boundary]
    segments = points[edges]
    if min_perimeter and len(edges):
        endpoints = edges.ravel()
        order = np.argsort(endpoints)
        vertices, owners = endpoints[order], order // 2
        attached = vertices[:-1] == vertices[1:]
        _, labels = _connected(len(edges), owners[:-1][attached], owners[1:][attached])
        lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        segments = segments[np.bincount(labels, weights=lengths)[labels] >= min_perimeter]
    return segments


def _connected(count, left, right):
    parents = np.arange(count)
    # Union all faces sharing an edge, including nonmanifold edges. Halve paths
    # in batches so a large connected surface doesn't need a Python loop per face.
    while True:
        a, b = parents[left], parents[right]
        different = a != b
        if not different.any():
            break
        a, b = a[different], b[different]
        np.minimum.at(parents, np.maximum(a, b), np.minimum(a, b))
        while np.any(parents[parents] != parents):
            parents = parents[parents]
    return np.unique(parents, return_inverse=True)


def _components(triangles):
    _, faces, shared = _ordered_edges(triangles)
    return _connected(len(triangles), faces[:-1][shared], faces[1:][shared])


def _measure_components(points, triangles, double_area, labels, count):
    bounds_min = np.full((count, 3), np.inf)
    bounds_max = np.full((count, 3), -np.inf)
    for axis in range(3):
        corners = points[triangles, axis]
        np.minimum.at(bounds_min[:, axis], labels, corners.min(axis=1))
        np.maximum.at(bounds_max[:, axis], labels, corners.max(axis=1))
    areas = np.bincount(labels, weights=double_area, minlength=count)
    extent = np.linalg.norm(bounds_max - bounds_min, axis=1)
    return areas, extent


def _outside_silhouettes(points, triangles, views):
    """Reject fully visible faces with repeated background votes and no foreground support."""
    possible = np.zeros(len(triangles), dtype=bool)
    outside = np.zeros(len(triangles), dtype=np.uint16)
    used, corners = np.unique(triangles, return_inverse=True)
    points = points[used]
    corners = corners.reshape(-1, 3)
    checked = 0
    for frame, mask in views:
        if not mask.any() or mask.all():
            continue
        width, height = frame["size"]
        matrix = np.asarray(frame["camera_matrix"])
        pose = np.asarray(frame["world_to_camera"])
        camera = points @ pose[:3, :3].T + pose[:3, 3]
        visible = (camera[:, 2] > frame["near"]) & (camera[:, 2] < frame["far"])
        safe_z = np.where(visible, camera[:, 2], 1.)
        xy = camera[:, :2] / safe_z[:, None]
        xy = xy @ matrix[:2, :2].T + matrix[:2, 2]
        corners_xy = xy[corners]
        visible = visible[corners].all(axis=1) & np.isfinite(corners_xy).all(axis=(1, 2))
        lo = np.where(visible[:, None], corners_xy.min(axis=1), -1.)
        hi = np.where(visible[:, None], corners_xy.max(axis=1), -1.)
        overlaps = visible & (hi >= 0).all(axis=1) & (lo < (width, height)).all(axis=1)
        full = visible & (lo >= 0).all(axis=1) & (hi < (width, height)).all(axis=1)
        # A mask pixel anywhere in the projected bounding box protects the face.
        integral = np.zeros((height + 1, width + 1), dtype=np.int32)
        integral[1:, 1:] = mask.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
        x0, y0 = np.floor(np.clip(lo, 0, (width - 1, height - 1))).astype(np.int32).T
        x1, y1 = np.ceil(np.clip(hi, 0, (width - 1, height - 1))).astype(np.int32).T + 1
        contains_mask = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0] > 0
        possible |= overlaps & contains_mask
        outside += full & ~contains_mask
        checked += 1
    return (outside >= 2) & ~possible, checked


def clean_faces(points, triangles, preset, silhouette_views=()):
    """Return the original indices of the retained triangles and cleanup metrics."""
    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles)
    stats = {"preset": preset, "triangles_before": len(triangles)}
    candidates = np.flatnonzero(((triangles >= 0) & (triangles < len(points))).all(axis=1))
    faces = triangles[candidates]
    corners = points[faces]
    finite = np.isfinite(corners).all(axis=(1, 2))
    candidates, faces, corners = candidates[finite], faces[finite], corners[finite]
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    max_edge_squared = np.maximum.reduce([np.einsum("ij,ij->i", edge, edge) for edge in (u, v, v - u)])
    double_area = np.linalg.norm(np.cross(u, v), axis=1)
    usable = np.isfinite(double_area) & (double_area > max_edge_squared * 1e-10)
    candidates, faces, double_area = candidates[usable], faces[usable], double_area[usable]
    stats["invalid_or_degenerate"] = len(triangles) - len(faces)

    # Coincident endpoints identify the same geometric edge, even if a format
    # stores two vertex indices at that position. Original attributes stay intact.
    _, same_position = np.unique(points, axis=0, return_inverse=True)
    topology = same_position[faces]
    _, unique = np.unique(np.sort(topology, axis=1), axis=0, return_index=True)
    unique.sort()
    stats["duplicate_faces"] = len(faces) - len(unique)
    faces, topology, double_area = faces[unique], topology[unique], double_area[unique]
    candidates = candidates[unique]
    groups, labels = _components(topology)
    stats["components_before"] = len(groups)
    if len(groups) and preset == "strong" and silhouette_views:
        outside, count = _outside_silhouettes(points, faces, silhouette_views)
        if count:
            stats.update(silhouette_views=count, silhouette_faces=int(outside.sum()))
        if outside.any():
            valid = ~outside
            faces, topology, double_area, candidates = faces[valid], topology[valid], double_area[valid], candidates[valid]
            groups, labels = _components(topology)
    if not len(groups):
        stats.update(components_after=0, fragment_faces=0, triangles_after=0)
        return candidates, stats

    area, extent = _measure_components(points, faces, double_area, labels, len(groups))
    dominant = area.argmax()
    area_limit, extent_limit = _FRAGMENTS[preset]
    debris = (area < area[dominant] * area_limit) & (extent < extent[dominant] * extent_limit)
    keep = ~debris[labels]
    stats.update(components_after=len(groups) - int(debris.sum()),
                 fragment_faces=int((~keep).sum()), triangles_after=int(keep.sum()))
    return candidates[keep], stats
