"""Typed values and execution context shared by the shot, frame and output nodes."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from .project import ShotProject, check_cancel

if TYPE_CHECKING:
    from .alignment import SceneAlignment
    from .job_preview import JobNode
    from .node_render import DepthStatus
    from .node_graph import Graph
    from .point_tracks import PointTrack
    from .scene_cubes import SceneCube


@dataclass(frozen=True)
class Clip:
    project: ShotProject
    camera: Camera | None = None  # Rectification recipe, if connected explicitly.
    image_reader: Callable | None = None  # Procedural RGB branch, sampled at the requested size.
    image_revision: Callable[[], str] | None = None


@dataclass(frozen=True)
class Camera:
    clip: Clip
    solution: dict
    alignment: SceneAlignment | None = None
    cubes: tuple[SceneCube, ...] = ()

    @cached_property
    def tracking_gaps(self) -> tuple[int, ...]:
        first, _ = self.clip.project.tracking_range
        return tuple(frame.get("plate_index", first + offset)
                     for offset, frame in enumerate(self.solution["frames"])
                     if frame.get("world_from_camera") is None)

    @cached_property
    def highest_error_frame(self) -> int | None:
        first, _ = self.clip.project.tracking_range
        frames = self.solution["frames"]
        peak = max((i for i, frame in enumerate(frames) if frame.get("p95_error_px") is not None),
                   key=lambda i: frames[i]["p95_error_px"], default=None)
        return frames[peak].get("plate_index", first + peak) if peak is not None else None


@dataclass(frozen=True)
class Tracks:
    clip: Clip
    tracks: tuple[PointTrack, ...]


@dataclass(frozen=True)
class TrackingMask:
    clip: Clip
    directory: Path


@dataclass(frozen=True)
class Splats:
    path: Path
    clip: Clip | None = None
    info: dict | None = None
    camera: Camera | None = None


@dataclass(frozen=True)
class Mesh:
    path: Path
    camera: Camera
    splats: Splats
    info: dict


class _FrameSamples:
    """Keep shared outputs alive only while evaluating a single frame request."""

    limit = 128 * 1024 * 1024

    def __init__(self, shared):
        self.shared = shared
        self.values = OrderedDict()
        self.size = 0

    def read(self, stream, index, max_side, cancel):
        if id(stream) not in self.shared:
            return stream.read(index, max_side=max_side, cancel=cancel)
        key = id(stream), index, max_side
        if key in self.values:
            self.values.move_to_end(key)
            return self.values[key][0]
        value = stream.read(index, max_side=max_side, cancel=cancel)
        size = getattr(getattr(value, "pixels", None), "nbytes", 0)
        size += getattr(getattr(value, "coverage", None), "nbytes", 0)
        if 0 < size <= self.limit:
            while self.size + size > self.limit:
                _, (_, evicted_size) = self.values.popitem(last=False)
                self.size -= evicted_size
            # A reader may fill the same ndarray for a later frame or resolution.
            value = deepcopy(value)
            self.values[key] = value, size
            self.size += size
        return value


_frame_samples = ContextVar("frame_samples", default=None)


@dataclass(frozen=True)
class FrameStream:
    kind: str
    clip: Clip
    read: Callable
    depth_status: DepthStatus | None = None
    read_refined: Callable | None = None
    fingerprint: str | None = None
    sources: tuple[FrameStream, ...] = field(default=(), repr=False, compare=False)

    @cached_property
    def _shared_sources(self):
        seen, shared = set(), set()
        pending = list(self.sources)
        while pending:
            stream = pending.pop()
            key = id(stream)
            if key in seen:
                shared.add(key)
            else:
                seen.add(key)
                pending.extend(stream.sources)
        return shared

    def sample(self, index, *, max_side=None, cancel=None, readonly=False):
        """Sample a frame. Readers that only inspect the pixels can borrow the shared buffers."""
        check_cancel(cancel)
        samples = _frame_samples.get()
        if samples is not None:
            value = samples.read(self, index, max_side, cancel)
            # Third-party readers may edit their input pixels in place.
            return value if readonly or not samples.shared else deepcopy(value)
        if not self.sources:
            return self.read(index, max_side=max_side, cancel=cancel)
        token = _frame_samples.set(_FrameSamples(self._shared_sources))
        try:
            return self.read(index, max_side=max_side, cancel=cancel)
        finally:
            _frame_samples.reset(token)


@dataclass(frozen=True)
class Context:
    project: ShotProject
    graph: Graph
    execute: bool = False
    progress: Callable | None = None
    cancel: Event | None = None
    destination: Path | None = None
    live: bool = False
    node_started: Callable[[JobNode], None] | None = None

    def node_dir(self, node_id: str) -> Path:
        return self.project.subdir("work") / "graph" / self.graph.node(node_id).id
