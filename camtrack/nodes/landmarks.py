"""Triangulate connected 2D tracks and add their points to a camera solution."""

from dataclasses import replace

from ..graph_shot import _require_same_shot, _solution_key, _stamp
from ..spatial_tracks import fit_tracks, include_landmarks, landmark_observations, landmark_rows
from ..node_api import CAMERA, NodeSpec, NodeType, TRACKS


def evaluate(ctx, node, inputs):
    camera, tracks = inputs["camera"], inputs["tracks"]
    _require_same_shot(camera.clip, tracks.clip)
    estimates = fit_tracks(camera.solution, tracks.tracks, cancel=ctx.cancel)
    rows = landmark_rows(tracks.tracks, estimates)
    if not rows:
        return camera
    # Track IDs are local to their own edits. Preserve other branches' points
    # and reuse IDs when two landmark nodes consume the same tracks.
    link = ctx.graph.source(node.id, "tracks")
    source = link.source if link is not None else node.id
    points = camera.solution["points"]
    used = {point["id"] for point in points}
    existing = {point.get("user_track_id"): point["id"] for point in points
                if point.get("graph_track_source") == source}
    next_id = min(used | {0}) - 1
    identifiers = {}
    for row in rows:
        original = row["id"]
        ident = existing.get(row["user_track_id"], original)
        if ident in used and row["user_track_id"] not in existing:
            ident = next_id
            next_id -= 1
        row.update(id=ident, graph_track_source=source)
        used.add(ident)
        identifiers[original] = ident
    ids = set(identifiers.values())
    original = {**camera.solution,
                "points": [point for point in points if point["id"] not in ids],
                "frames": [dict(frame, observations=[v for v in frame.get("observations", ()) if v[0] not in ids])
                           for frame in camera.solution["frames"]]}
    observations = {index: [[identifiers[ident], x, y, error] for ident, x, y, error in records if ident in identifiers]
                    for index, records in landmark_observations(estimates).items()}
    solution = include_landmarks(original, rows, observations)
    solution["graph_signature"] = _stamp(_solution_key(camera.solution), "landmarks", rows, observations)
    return replace(camera, solution=solution)


SPEC = NodeSpec("Пространственные точки", "target", (CAMERA, TRACKS), (CAMERA,), group="Сцена и оптика")
NODE = NodeType("landmarks", SPEC, evaluate, order=110)
