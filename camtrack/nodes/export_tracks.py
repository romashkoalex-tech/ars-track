"""Write connected manual tracks within their branch range to CSV."""

from dataclasses import replace

from ..graph_outputs import _bounds, _metadata, publish
from ..point_tracks import write_tracks_csv
from ..project import check_cancel, write_json
from ..node_api import NodeSpec, NodeType, TRACKS


def _tracks_output(ctx, node, inputs, stage):
    data = inputs["tracks"]
    first, last = _bounds(data.clip)

    def selected_tracks():
        for track in data.tracks:
            check_cancel(ctx.cancel)
            samples = {index: sample for index, sample in track.samples.items() if first <= index <= last}
            if samples:
                yield replace(track, samples=samples)

    stage.mkdir()
    write_tracks_csv(stage / "tracks.csv", data.clip.project, selected_tracks())
    metadata = _metadata(ctx, node, data.clip)
    write_json(stage / "tracks.json", {**metadata, "space": "original", "track_file": "tracks.csv"}, pretty=True)


def evaluate(ctx, node, inputs):
    return publish(ctx, lambda stage: _tracks_output(ctx, node, inputs, stage))


SPEC = NodeSpec("Экспорт треков CSV", "export", (TRACKS,), group="Вывод")
NODE = NodeType("export_tracks", SPEC, evaluate, output=True, order=300)
