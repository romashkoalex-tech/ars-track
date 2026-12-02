"""Display-size footage, bounded lookahead and absolute transport seeking."""

from collections import OrderedDict
import math
import os
from threading import Lock

from PySide6.QtCore import QIODevice, QSaveFile, QSize, Qt
from PySide6.QtGui import QImage, QImageReader
from PySide6.QtWidgets import QSlider, QStyle, QStyleOptionSlider

from .preview_media import PROXY_EDGE, proxy_path


DECODE_WORKERS = min(8, max(1, (os.cpu_count() or 4) - 1))
MIB = 1024 * 1024


def display_size(source, panel, dpr):
    w, h = source
    fit = min(panel[0] / w, panel[1] / h) * dpr
    # Buckets avoid redecoding for a one-pixel movement of the splitter.
    longest = max(w, h)
    scale = min(1., max(64, math.ceil(longest * fit / 64) * 64) / longest)
    return max(1, round(w * scale)), max(1, round(h * scale))


def read_plate(path, size):
    reader = QImageReader(str(path))
    reader.setScaledSize(QSize(*size))
    return reader.read()


def preview_size(source, max_side):
    factor = min(1., max_side / max(source))
    return tuple(max(1, round(side * factor)) for side in source)


def read_preview_plate(path, size, *, source_size, proxies):
    if max(source_size) <= PROXY_EDGE or max(size) > PROXY_EDGE:
        return read_plate(path, size)
    try:
        proxy = proxy_path(proxies, path)
        if proxy.is_file():
            image = read_plate(proxy, size)
            if not image.isNull():
                return image
    except OSError:
        proxy = None
    image = read_plate(path, preview_size(source_size, PROXY_EDGE))
    if image.isNull():
        return image
    if proxy is not None:
        try:
            proxy.parent.mkdir(parents=True, exist_ok=True)
            staged = QSaveFile(str(proxy))
            if staged.open(QIODevice.OpenModeFlag.WriteOnly) and image.save(staged, "JPEG", 92):
                staged.commit()
        except OSError:
            pass  # A read-only project can still be played from memory.
    if (image.width(), image.height()) != size:
        return image.scaled(*size, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return image


def _lookahead(index, direction, loop, bounds, count):
    yield index
    first, last = bounds
    if not direction:
        return
    for step in range(1, min(count, last - first + 1)):
        target = index + direction * step
        if loop:
            target = first + (target - first) % (last - first + 1)
        if not first <= target <= last:
            break
        yield target


class PreviewPlates:
    """Share a small, bounded decode cache between the UI and the graph worker."""

    def __init__(self, project, pool):
        self.project = project
        self.pool = pool
        self.proxies = project.subdir("work") / "playback-v1"
        self.source = project.image_size
        self.workers = max(1, min(DECODE_WORKERS, 256 * MIB // (self.source[0] * self.source[1] * 4)))
        self._lock = Lock()
        self._pending = {}
        self._images = OrderedDict()
        self._bytes = 0

    def _decode(self, index, size):
        return read_preview_plate(self.project.frame_path(index), size, source_size=self.source, proxies=self.proxies)

    def pending_futures(self):
        with self._lock:
            return tuple(self._pending.values())

    def _collect(self, protected):
        for key, future in tuple(self._pending.items()):
            if not future.done():
                continue
            del self._pending[key]
            if future.cancelled():
                continue
            try:
                image = future.result()
            except (OSError, RuntimeError):
                image = QImage()
            self._remember(key, image)
        self._trim(protected)

    def _remember(self, key, image):
        previous = self._images.pop(key, None)
        if previous is not None:
            self._bytes -= previous.sizeInBytes()
        self._images[key] = image
        self._bytes += image.sizeInBytes()

    def _trim(self, protected):
        while (self._bytes > 128 * MIB or len(self._images) > 160) and len(self._images) > 1:
            key = next((key for key in self._images if key != protected), None)
            if key is None:
                break
            self._bytes -= self._images.pop(key).sizeInBytes()

    def prepare(self, index, max_side, direction, loop, *, bounds=None):
        if not 0 <= index < len(self.project.frames):
            return
        size = preview_size(self.source, max_side)
        wanted = tuple(_lookahead(index, direction, loop, bounds or self.project.tracking_range, self.workers + 3))
        with self._lock:
            self._collect((index, size))
            for frame in wanted:
                if len(self._pending) >= self.workers:
                    break
                key = frame, size
                if key not in self._images and key not in self._pending:
                    self._pending[key] = self.pool.submit(self._decode, frame, size)

    def image(self, index, max_side):
        size = preview_size(self.source, max_side)
        key = index, size
        with self._lock:
            self._collect(key)
            image = self._images.get(key)
            if image is not None:
                self._images.move_to_end(key)
                return image
            future = self._pending.get(key)
            # A scrub target can be outside the lookahead. Decode it on the graph worker
            # instead of lining up behind all the prefetched frames.
        if future is not None:
            return future.result()
        image = self._decode(index, size)
        if not image.isNull():
            with self._lock:
                self._remember(key, image)
                self._trim(key)
        return image

    def ready(self, index, max_side, direction, loop, *, bounds=None):
        size = preview_size(self.source, max_side)
        with self._lock:
            self._collect((index, size))
            return all((frame, size) in self._images
                       for frame in _lookahead(index, direction, loop, bounds or self.project.tracking_range, 3))


class FrameSlider(QSlider):
    """Use the handle centers, rather than page steps, for all mouse seeks."""

    def track_span(self):
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        control = QStyle.ComplexControl.CC_Slider
        groove = self.style().subControlRect(control, option, QStyle.SubControl.SC_SliderGroove, self)
        handle = self.style().subControlRect(control, option, QStyle.SubControl.SC_SliderHandle, self)
        half = (handle.width() - 1) / 2
        ends = (groove.left() + half, groove.right() - half)
        return ends[::-1] if option.upsideDown else ends

    def _seek(self, event):
        left, right = self.track_span()
        fraction = (event.position().x() - left) / (right - left) if right != left else 0.
        fraction = min(1., max(0., fraction))
        self.setSliderPosition(self.minimum() + round((self.maximum() - self.minimum()) * fraction))
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            self.setSliderDown(True)
            self._seek(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown() and event.buttons() & Qt.MouseButton.LeftButton:
            self._seek(event)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.isSliderDown() and event.button() == Qt.MouseButton.LeftButton:
            self._seek(event)
            self.setSliderDown(False)
        else:
            super().mouseReleaseEvent(event)


class SplitPlateBuffer:
    def __init__(self, pool):
        self.pool = pool
        self.key = None
        self.pending = {}
        self.images = OrderedDict()
        self.bytes = 0

    def reset(self):
        for future in self.pending.values():
            future.cancel()
        self.pending.clear()
        self.images.clear()
        self.bytes = 0
        self.key = None

    def request(self, project, size, index, direction, loop, *, bounds=None, decoder=read_plate):
        key = (project.directory, size)
        if key != self.key:
            self.reset()
            self.key = key
        w, h = project.image_size
        # Each PNG decoder can temporarily hold a full-size source image.
        workers = max(1, min(DECODE_WORKERS, 256 * MIB // (w * h * 4)))
        capacity = max(2, min(24, 96 * MIB // (size[0] * size[1] * 4)))
        wanted = list(_lookahead(index, direction, loop, bounds or project.tracking_range, capacity))
        for target, future in list(self.pending.items()):
            if future.done():
                del self.pending[target]
                try:
                    image = future.result()
                except (OSError, RuntimeError):
                    # Match QImageReader's usual result for an unreadable plate.
                    image = QImage()
                self.images[target] = image
                self.bytes += image.sizeInBytes()
            elif target not in wanted and future.cancel():
                del self.pending[target]
        # Keep the most recently shown plates for reverse playback and short loops.
        while (self.bytes > 128 * MIB and len(self.images) > 1) or len(self.images) > 256:
            _, image = self.images.popitem(last=False)
            self.bytes -= image.sizeInBytes()
        for target in wanted:
            if len(self.pending) >= workers:
                break
            if target not in self.images and target not in self.pending:
                self.pending[target] = self.pool.submit(decoder, project.frame_path(target), size)
        return wanted

    def image(self, index):
        image = self.images.get(index)
        if image is not None:
            self.images.move_to_end(index)
        return image

    def previous_ready(self, index, direction, shown, loop, bounds):
        if not direction:
            return None
        candidates = _lookahead(index, -direction, loop, bounds, 9)
        next(candidates)
        for candidate in candidates:
            if candidate == shown:
                break
            image = self.image(candidate)
            if image is not None and not image.isNull():
                return candidate, image
        return None
