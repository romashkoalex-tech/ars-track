"""User-placed image tracks. Coordinates use the original plate's pixel edges."""

from dataclasses import dataclass, replace
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import cv2
import numpy as np

from .i18n import Message
from .job_preview import JobFrame
from .project import check_cancel, read_gray


MIN_RADIUS = 6
MAX_RADIUS = 96
DEFAULT_RADIUS = 24


@dataclass(frozen=True)
class Sample:
    x: float
    y: float
    manual: bool


@dataclass(frozen=True)
class PointTrack:
    id: int
    name: str
    radius: int
    samples: dict[int, Sample]
    static: bool = False

    def record(self):
        return {
            "id": self.id, "name": self.name, "radius": self.radius, "static": self.static,
            "samples": [[index, sample.x, sample.y, sample.manual] for index, sample in sorted(self.samples.items())],
        }


def load_point_tracks(records, frame_count, size):
    tracks = {}
    if not isinstance(records, list):
        return tracks
    width, height = size
    for record in records:
        if not isinstance(record, dict):
            continue
        ident, name, radius, rows = (record.get(key) for key in ("id", "name", "radius", "samples"))
        if (type(ident) is not int or ident <= 0 or ident in tracks or not isinstance(name, str)
                or type(radius) is not int or not MIN_RADIUS <= radius <= MAX_RADIUS or not isinstance(rows, list)):
            continue
        samples = {}
        for row in rows:
            if not isinstance(row, list) or len(row) != 4:
                continue
            index, x, y, manual = row
            if (type(index) is int and 0 <= index < frame_count and type(manual) is bool
                    and type(x) in (int, float) and 0 <= x < width and type(y) in (int, float) and 0 <= y < height):
                samples[index] = Sample(float(x), float(y), manual)
        if samples:
            tracks[ident] = PointTrack(ident, name, radius, samples, record.get("static") is True)
    return tracks


def _fits(position, radius, image):
    x, y = position
    height, width = image.shape
    border = radius + .5
    return border <= x <= width - border and border <= y <= height - border


def _patch(image, position, radius):
    side = 2 * radius + 1
    return cv2.getRectSubPix(image, (side, side), (float(position[0] - .5), float(position[1] - .5)))


def _similarity(first, second):
    if second.std() < 3.:
        return -1.
    return float(cv2.matchTemplate(second, first, cv2.TM_CCOEFF_NORMED)[0, 0])


def _advance(previous, current, position, radius, anchor):
    x, y = position
    pad = min(420, max(120, 4 * radius))
    left, top = max(0, int(x) - pad), max(0, int(y) - pad)
    right, bottom = int(x) + pad + 1, int(y) + pad + 1
    first, second = previous[top:bottom, left:right], current[top:bottom, left:right]
    offset = np.array([left + .5, top + .5])
    old = np.asarray(position - offset, dtype=np.float32).reshape(1, 1, 2)
    side = 2 * radius + 1
    flow = dict(winSize=(side, side), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .015))
    new, ok, _ = cv2.calcOpticalFlowPyrLK(first, second, old, None, **flow)
    if not ok[0, 0] or not np.isfinite(new).all():
        return None
    proposed = new[0, 0].astype(float) + offset
    if not _fits(proposed, radius, current):
        return None
    backward, ok, _ = cv2.calcOpticalFlowPyrLK(second, first, new, None, **flow)
    if not ok[0, 0] or not np.isfinite(backward).all() or np.linalg.norm(backward - old) > 1.25:
        return None

    patch = _patch(current, proposed, radius)
    if (_similarity(_patch(previous, position, radius), patch) < .76
            or _similarity(anchor, patch) < .50):
        return None
    return proposed, patch


def follow_point(project, track, index, direction, *, progress=None, cancel=None, live=None):
    """Recompute the requested span, leaving gaps until the next manual sample."""
    first, last = project.tracking_range
    if index not in track.samples or not first <= index <= last or direction not in (-1, 0, 1):
        raise ValueError(Message("Поставьте точку на кадре внутри диапазона трекинга."))
    check_cancel(cancel)
    start_image = read_gray(project.frame_path(index))
    seed = track.samples[index]
    start = np.array((seed.x, seed.y), dtype=float)
    radius = track.radius
    if not _fits(start, radius, start_image):
        raise ValueError(Message("Область выходит за границу кадра. Уменьшите радиус или перенесите точку."))
    reference = _patch(start_image, start, radius)
    if reference.std() < 4.:
        raise ValueError(Message("Внутри области мало деталей. Выберите контрастную точку или увеличьте радиус."))

    samples = track.samples.copy()
    gaps = []
    count = 0
    completed = 0
    total = (last - index if direction >= 0 else 0) + (index - first if direction <= 0 else 0)
    displayed = 0.
    for step in ((1, -1) if direction == 0 else (direction,)):
        stop = last if step > 0 else first
        previous, position, anchor = start_image, start, reference
        gap_started = False
        for distance, target in enumerate(range(index + step, stop + step, step), start=1):
            check_cancel(cancel)
            if progress and (completed in (0, 1) or completed % 12 == 0):
                progress(Message("Трекинг 2D-точки · обработано {0} / {1}", completed, total))
            completed += 1
            known = samples.get(target)
            if known and known.manual:
                previous = read_gray(project.frame_path(target))
                position = np.array((known.x, known.y), dtype=float)
                anchor = _patch(previous, position, radius) if _fits(position, radius, previous) else None
                if anchor is not None and anchor.std() < 4.:
                    anchor = None
                gap_started = False
                continue
            samples.pop(target, None)
            if anchor is None:
                if not gap_started:
                    gaps.append(target)
                    gap_started = True
                continue
            current = read_gray(project.frame_path(target))
            if current.shape != previous.shape:
                raise ValueError(Message("Размер кадра изменился во время трекинга."))
            moved = _advance(previous, current, position, radius, anchor)
            if moved is None:
                gaps.append(target)
                anchor = None
                gap_started = True
                continue
            position, patch = moved
            previous = current
            samples[target] = Sample(round(float(position[0]), 4), round(float(position[1]), 4), False)
            # Refresh a validated patch periodically as its apparent size or lighting changes.
            if distance % 8 == 0:
                anchor = patch
            count += 1
            if live and time.monotonic() - displayed >= .075:
                live(JobFrame(target, Message("Трекинг 2D-точки"), (tuple(position),), radius))
                displayed = time.monotonic()
    check_cancel(cancel)
    if progress and total:
        progress(Message("Трекинг 2D-точки · обработано {0} / {1}", completed, total))
    return replace(track, samples=samples), count, gaps


def write_tracks_csv(path: Path, project, tracks) -> None:
    """Export measured samples on the full project timeline, leaving gaps unfilled."""
    with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", suffix=".tmp", dir=path.parent,
                            delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(("track_id", "track_name", "frame", "project_index", "time_seconds", "fps",
                             "x_px", "y_px", "sample_type", "source_frame_index", "source_time_seconds"))
            for track in tracks:
                name = track.name
                if name.lstrip().startswith(("=", "+", "-", "@")):
                    name = "'" + name
                for index, sample in sorted(track.samples.items()):
                    frame = project.frames[index]
                    writer.writerow((track.id, name, index + 1, index, frame["time_seconds"], project.fps,
                                     sample.x, sample.y, "manual" if sample.manual else "tracked",
                                     frame.get("source_frame"), frame.get("source_time_seconds")))
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
