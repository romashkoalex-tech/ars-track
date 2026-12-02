"""Load an independent image or video branch for compositing and tracking."""

from pathlib import Path

import cv2
import numpy as np

from ..graph_shot import _cache, _file_stamp, _stamp
from ..graph_types import Clip
from ..i18n import Message
from ..image_streams import image_clip, resize_pixels
from ..local_tools import find_ffmpeg, find_ffprobe
from ..node_api import IMAGE, NodeSpec, NodeType, string
from ..project import ShotProject, check_cancel, import_video, project_asset_path


_IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_MEDIA_FILTER = "Изображения и видео (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.mp4 *.mov *.avi *.mkv *.mxf *.webm *.m4v)"


def _open_still(ctx, node, path):
    check_cancel(ctx.cancel)
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(Message("Не удалось открыть изображение {0}.", path.name))
    pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pixels.setflags(write=False)

    def read(_index, size, _cancel):
        return resize_pixels(pixels, size)

    return image_clip(ctx, node, ctx.project, pixels.shape[1::-1], read,
                      lambda: _file_stamp(path), source_key=str(path))


def _open_video(ctx, node, path):
    signature = _stamp("media-file-v1", str(path), _file_stamp(path))
    cache = ctx.node_dir(node.id) / "cache"
    cached_project = None

    def valid(record):
        nonlocal cached_project
        name = record["project"]
        target = (cache / name).resolve()
        if Path(name).name != name or target.parent != cache.resolve():
            return False
        cached_project = ShotProject.open(target)
        return bool(cached_project.frames)

    def compute(parent):
        nonlocal cached_project
        ffmpeg, ffprobe = find_ffmpeg(), find_ffprobe()
        if ffmpeg is None or ffprobe is None:
            raise RuntimeError(Message("Для открытия видео нужны FFmpeg и FFprobe."))
        cached_project = import_video(path, parent, ffmpeg=ffmpeg, ffprobe=ffprobe,
                                      progress=ctx.progress, cancel=ctx.cancel)
        return {"project": cached_project.directory.name}

    _cache(ctx, node, signature, SPEC.title, compute, valid=valid)
    return Clip(cached_project)


def evaluate(ctx, node, _inputs):
    media = node.params["path"]
    if not media:
        raise ValueError(Message("Выберите изображение или видео в параметрах ноды."))
    path = project_asset_path(ctx.project.directory, media).resolve(strict=True)
    if not path.is_file():
        raise ValueError(Message("Выбранный путь не является медиафайлом."))
    return _open_still(ctx, node, path) if path.suffix.lower() in _IMAGES else _open_video(ctx, node, path)


SPEC = NodeSpec("Медиафайл", "film", outputs=(IMAGE,), parameters=(
    string("path", "", "Файл изображения или видео", file_filter=_MEDIA_FILTER),
), group="Источники")
NODE = NodeType("media_file", SPEC, evaluate, order=20)
