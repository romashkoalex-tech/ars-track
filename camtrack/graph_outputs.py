"""Atomic publication and sampling helpers shared by export nodes."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from .exporter import export_shot
from .graph_frames import clip_renderer
from .graph_types import Context, FrameStream
from .i18n import Message
from .project import check_cancel, report, write_json


# Kept for callers that list the legacy built-in export tools.
OUTPUT_KINDS = frozenset(("png", "exr_depth", "export_camera", "export_plates", "export_lens",
                          "export_geometry", "export_tracks", "export_splat_passes", "reconstruct_mesh"))


def _bounds(clip):
    first, last = clip.project.tracking_range
    if not 0 <= first <= last < len(clip.project.frames):
        raise ValueError(Message("Диапазон экспорта выходит за границы шота."))
    return first, last


def _metadata(ctx, node, clip=None):
    metadata = {"version": 1, "node_id": node.id, "graph": ctx.graph.as_dict()}
    if clip is not None:
        metadata.update(fps=clip.project.fps, resolution=list(clip.project.image_size), plate_range=list(_bounds(clip)))
    return metadata


def _sequence_space(clip, first, last):
    if clip.camera is None:
        return {"space": "original"}
    renderer = clip_renderer(clip)
    original = [index for index in range(first, last + 1) if renderer.space(index) == "original"]
    if not original:
        return {"space": "undistorted"}
    if len(original) == last - first + 1:
        return {"space": "original"}
    return {"space": "mixed", "original_plate_indices": original}


def write_sequence(ctx, node, stream: FrameStream, extension, manifest, encoding, caption, write_frame,
                   *, metadata=None, write_batch=None):
    def write(stage):
        first, last = _bounds(stream.clip)
        count = last - first + 1
        record = _metadata(ctx, node, stream.clip)
        record.update(_sequence_space(stream.clip, first, last))
        record.update(sequence="{plate_index:06d}" + extension, format=encoding)
        if metadata:
            record.update(metadata)

        def frame_written(row):
            if row == 1 or row == count or row % 10 == 0:
                report(ctx.progress, Message(caption, row, count))

        if write_batch is None or not write_batch(stage, stream.clip, first, last, frame_written, ctx.cancel):
            stage.mkdir()
            for row, index in enumerate(range(first, last + 1), 1):
                check_cancel(ctx.cancel)
                value = stream.sample(index, cancel=ctx.cancel)
                if value.pixels.shape[:2] != stream.clip.project.image_size[::-1]:
                    raise ValueError(Message("Размер кадра {0} не совпадает с разрешением ветки.", index + 1))
                write_frame(stage / f"{index:06d}{extension}", value, record)
                frame_written(row)
        write_json(stage / manifest, record, pretty=True)

    return publish(ctx, write)


def write_camera_files(ctx, camera, stage, *, make_fbx=False, make_blend=False, **options):
    project = camera.clip.project
    result = export_shot(
        camera.solution, project.frames_dir, stage, fps=project.fps, name=project.data.get("title"),
        alignment=camera.alignment, progress=ctx.progress, cancel=ctx.cancel,
        make_fbx=make_fbx, make_blend=make_blend, **options,
    )
    for warning in result.get("warnings", ()):
        report(ctx.progress, warning)
    return result


def publish(ctx: Context, write) -> Path:
    check_cancel(ctx.cancel)
    if not ctx.execute or ctx.destination is None:
        raise ValueError(Message("Запустите экспорт из параметров ноды."))
    destination = Path(ctx.destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(Message("Папка экспорта уже существует · {0}", destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".node-export-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "files"
        write(stage)
        check_cancel(ctx.cancel)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(Message("Папка экспорта уже существует · {0}", destination))
        stage.rename(destination)
    return destination


def evaluate_output(ctx: Context, node, inputs) -> Path:
    from .node_catalog import CATALOG

    if node.kind == "reconstruct_mesh":
        from .nodes.reconstruct_mesh import _reconstruct

        return publish(ctx, lambda stage: _reconstruct(ctx, node, inputs["camera"], inputs["splats"], stage))
    return CATALOG[node.kind].evaluate(ctx, node, inputs)
