"""Identify disposable playback images by their authoritative plate files."""

from pathlib import Path


PROXY_EDGE = 1280


def proxy_path(directory: Path, frame: Path) -> Path:
    stamp = frame.stat()
    return directory / f"{frame.stem}-{stamp.st_size:x}-{stamp.st_mtime_ns:x}.jpg"
