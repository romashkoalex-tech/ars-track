"""Intermediate measurements sent to the shot viewer while a job is running."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import math
import sqlite3
import struct

import numpy as np

from .i18n import Message


@dataclass(frozen=True)
class JobNode:
    id: str
    kind: str
    index: int = 0
    total: int = 1


@dataclass(frozen=True)
class JobFrame:
    index: int  # zero-based index on the project's plate timeline
    caption: str
    points: tuple = ()
    radius: int | None = None
    png: bytes | None = None  # for real intermediate renders and corrected plates


def frame_preview(frame, caption):
    rows = frame.get("observations", ())
    stride = max(1, math.ceil(len(rows) / 480))
    return JobFrame(frame.get("plate_index", frame["index"]), caption,
                    tuple((row[1], row[2]) for row in rows[::stride]))


class ColmapPreview:
    def __init__(self, frames, publish):
        self.indices = {frame["file_name"]: frame.get("plate_index", frame["index"]) for frame in frames}
        self.publish = publish
        self.previous_feature = None
        self.previous_snapshot = None

    def features(self, database):
        if not database.is_file():
            return
        try:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=.02)) as db:
                row = db.execute(
                    "SELECT images.name, keypoints.rows, keypoints.cols, keypoints.data "
                    "FROM keypoints JOIN images USING (image_id) WHERE keypoints.rows>0 "
                    "ORDER BY keypoints.image_id DESC LIMIT 1",
                ).fetchone()
            if row is None:
                return
            name, count, cols, payload = row
            if name == self.previous_feature or name not in self.indices or cols < 2:
                return
            points = np.frombuffer(payload, dtype="<f4").reshape(count, cols)[:, :2]
            stride = max(1, math.ceil(len(points) / 480))
            self.previous_feature = name
            self.publish(JobFrame(self.indices[name], Message("Поиск точек SIFT"),
                                  tuple(map(tuple, points[::stride]))))
        except (sqlite3.Error, OSError, TypeError, ValueError):
            # The extractor can still be writing or exclusively locking the database.
            return

    def snapshot(self, directory):
        try:
            models = [path for path in directory.iterdir() if (path / "points3D.bin").is_file()]
            latest = max(models, key=lambda path: (path / "images.bin").stat().st_mtime_ns, default=None)
            if latest is None or latest == self.previous_snapshot:
                return
            shots, count = _registered_image(latest / "images.bin", self.indices)
            self.previous_snapshot = latest
            if shots:
                index, points = shots
                self.publish(JobFrame(index, Message("COLMAP · зарегистрировано кадров {0}", count), points))
        except (OSError, ValueError, struct.error):
            return


def _registered_image(path: Path, indices):
    """Read only the 2D measurements needed from a COLMAP binary snapshot."""
    record = np.dtype([("x", "<f8"), ("y", "<f8"), ("point", "<i8")])
    choice = None
    with path.open("rb") as reader:
        count, = struct.unpack("<Q", reader.read(8))
        file_size = path.stat().st_size
        if count > file_size // 73:
            raise ValueError("Incomplete image snapshot")
        for _ in range(count):
            if len(reader.read(64)) != 64:  # image id, quaternion, translation, camera id
                raise ValueError("Incomplete image record")
            name = bytearray()
            for _ in range(4096):
                char = reader.read(1)
                if char == b"\0":
                    break
                if not char:
                    raise ValueError("Incomplete image name")
                name.extend(char)
            else:
                raise ValueError("Image name is too long")
            points, = struct.unpack("<Q", reader.read(8))
            start = reader.tell()
            end = start + points * record.itemsize
            if end > file_size:
                raise ValueError("Incomplete COLMAP keypoints")
            index = indices.get(name.decode("utf-8"))
            if index is not None and points and (choice is None or index > choice[0]):
                choice = index, start, points
            reader.seek(end)
        if choice is None:
            return None, count
        index, start, points = choice
        reader.seek(start)
        raw = np.frombuffer(reader.read(points * record.itemsize), dtype=record)
        kept = raw[(raw["point"] >= 0) & np.isfinite(raw["x"]) & np.isfinite(raw["y"])]
    stride = max(1, math.ceil(len(kept) / 480))
    return (index, tuple(zip(kept["x"][::stride], kept["y"][::stride]))), count
