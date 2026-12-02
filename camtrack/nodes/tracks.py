"""Read manual 2D tracks across the connected range."""

from dataclasses import replace

from ..graph_shot import EDIT_SOURCES, _require_same_shot, edit_project
from ..graph_types import Clip, Tracks
from ..point_tracks import load_point_tracks
from ..node_api import choice, IMAGE, NodeSpec, NodeType, TRACKS


def evaluate(ctx, node, inputs):
    clip = inputs["image"]
    if node.params.get("source") == "project":
        scoped = ctx.project
        _require_same_shot(clip, Clip(scoped))
    else:
        scoped = edit_project(ctx, node, clip)
    tracks = load_point_tracks(scoped.data.get("point_tracks"), len(scoped.frames), scoped.image_size).values()
    first, last = clip.project.tracking_range
    clipped = [replace(track, samples={i: row for i, row in track.samples.items() if first <= i <= last})
               for track in tracks]
    return Tracks(Clip(clip.project), tuple(track for track in clipped if track.samples))


SPEC = NodeSpec("Ручные 2D-треки", "target", (IMAGE,), (TRACKS,), (
    choice("source", "node", "Источник данных", EDIT_SOURCES),
), "Трекинг")
NODE = NodeType("tracks", SPEC, evaluate, inline_tool="tracks", order=70)
