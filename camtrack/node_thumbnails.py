"""Quiet, read-only frame previews for the visible cards in a workflow graph."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtGui import QImage

from .graph_frames import plate_stream
from .graph_runtime import GraphRunner
from .graph_shot import read_tracking_mask
from .graph_types import Clip, Context, FrameStream, TrackingMask
from .node_editor import _image
from .playback import preview_size, read_plate


_THUMBNAIL_EDGE = 256
_BATCH_SIZE = 4
_VISIBLE_LIMIT = 48
_IMAGE_CACHE_LIMIT = 96
_RESOLVED_LIMIT = 24
_DEBOUNCE_MS = 45


class ThumbnailRenderer:
    """Keep a small set of graph values on the thumbnail worker alone."""

    def __init__(self):
        self._scope = None
        self._runner = None
        self._resolved = set()
        self._plates = {}

    def render(self, scope, project, graph, index, targets, cancel):
        keys = {(ident, port) for ident, port, _ in targets}
        # Resolved streams can retain decoded masks and correction maps. Do not
        # retain every branch when a user pans across a particularly large graph.
        if (self._runner is None or scope != self._scope or self._runner.context.cancel.is_set()
                or len(self._resolved | keys) > _RESOLVED_LIMIT):
            self._scope = scope
            self._runner = GraphRunner(Context(project, graph, execute=False, cancel=cancel))
            self._resolved.clear()
            self._plates.clear()
        else:
            if self._runner.graph is not graph:
                self._runner.update_preview_graph(graph)
            self._runner.context = replace(self._runner.context, cancel=cancel)
        self._resolved.update(keys)
        images, raw = {}, {}
        for ident, port, kind in targets:
            if cancel.is_set():
                break
            target = ident, port, kind
            try:
                value = self._runner.evaluate(ident, port)
                images[target] = self._sample(value, index, raw, cancel)
            except (OSError, RuntimeError, ValueError, KeyError, cv2.error):
                # Unconnected inputs, uncached effects and out-of-range frames
                # leave an empty card slot. The main viewer explains the issue.
                images[target] = QImage()
        return images

    def _sample(self, value, index, raw, cancel):
        if not isinstance(value, (Clip, FrameStream, TrackingMask)):
            return QImage()
        clip = value if isinstance(value, Clip) else value.clip
        project = clip.project
        first, last = project.tracking_range
        if first > last:
            return QImage()
        # A card still represents its own output when the playhead is outside its clip.
        index = min(last, max(first, index))
        if isinstance(value, Clip):
            if value.camera is None and value.image_reader is None:
                path = project.frame_path(index)
                size = preview_size(project.image_size, _THUMBNAIL_EDGE)
                key = path, size
                if key not in raw:
                    raw[key] = read_plate(path, size)
                return raw[key]
            stream = self._plates.get(id(value))
            if stream is None:
                stream = plate_stream(value)
                self._plates[id(value)] = stream
            return _image(stream.sample(index, max_side=_THUMBNAIL_EDGE, cancel=cancel).pixels)
        if isinstance(value, FrameStream):
            sample = value.sample(index, max_side=_THUMBNAIL_EDGE, cancel=cancel, readonly=True)
            if value.kind == "depth":
                return _image(sample.display())
            if value.kind == "matte":
                return _image(np.rint(np.clip(sample.pixels, 0., 1.) * 255.))
            return _image(sample.pixels)
        pixels = 255 - read_tracking_mask(value, index)
        size = preview_size(pixels.shape[::-1], _THUMBNAIL_EDGE)
        if size != pixels.shape[::-1]:
            pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
        return _image(pixels)


class NodeThumbnails(QObject):
    """Debounce card visibility and frame changes, progressively filling small batches."""

    _ready = Signal()

    def __init__(self, canvas, current_frame):
        super().__init__(canvas)
        self._canvas = canvas
        self._current_frame = current_frame
        self._worker = ThumbnailRenderer()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="node-thumbnails")
        self._timer = QTimer(self, singleShot=True, interval=_DEBOUNCE_MS)
        self._timer.timeout.connect(self._start)
        self._ready.connect(self._finish, Qt.ConnectionType.QueuedConnection)
        canvas.thumbnail_targets_changed.connect(self.schedule)
        self._revision = object()
        self._scope = self._frame_key = self._pending = None
        self._images = OrderedDict()
        self._closed = False

    def _request(self):
        if not self._canvas.isVisible():
            return None
        return self._current_frame()

    def schedule(self):
        if self._closed:
            return
        request = self._request()
        if request is None:
            self._timer.stop()
            self._cancel()
            return
        project, graph, index = request
        scope = self._revision, id(project), graph.evaluation_token
        if scope != self._scope:
            self._images.clear()
            self._scope = scope
            self._canvas.set_thumbnails({})
        key = scope, index
        if key != self._frame_key:
            self._cancel()
            self._frame_key = key
        self._timer.start()

    def reset(self):
        self._timer.stop()
        self._cancel()
        self._revision = object()
        self._scope = self._frame_key = None
        # An in-flight batch owns its original resolver until the read stops.
        # The editor can discard it immediately, including cached mmap handles.
        self._worker = ThumbnailRenderer()
        self._images.clear()
        self._canvas.set_thumbnails({})

    def _cancel(self):
        if self._pending is not None:
            _, _, _, cancel = self._pending
            cancel.set()

    def _start(self):
        request = self._request()
        if self._closed or request is None:
            return
        project, graph, index = request
        scope = self._revision, id(project), graph.evaluation_token
        key = scope, index
        if key != self._frame_key:
            self.schedule()
            return
        visible, missing = {}, []
        for target in self._canvas.thumbnail_targets()[:_VISIBLE_LIMIT]:
            image_key = index, target
            if image_key in self._images:
                visible[target[0]] = self._images[image_key]
                self._images.move_to_end(image_key)
            else:
                missing.append(target)
        self._canvas.set_thumbnails(visible, pending=(ident for ident, _port, _kind in missing))
        if missing and self._pending is None:
            targets = tuple(missing[:_BATCH_SIZE])
            cancel = Event()
            future = self._pool.submit(self._worker.render, scope, project, graph, index, targets, cancel)
            self._pending = future, key, targets, cancel
            future.add_done_callback(self._notify)

    def _notify(self, _future):
        try:
            self._ready.emit()
        except RuntimeError:
            pass  # The canvas may have closed during a decode.

    def _finish(self):
        pending, self._pending = self._pending, None
        if pending is None or self._closed:
            return
        future, key, targets, cancel = pending
        if key == self._frame_key and not cancel.is_set():
            try:
                images = future.result()
            except Exception:
                images = {}
            for target in targets:
                self._images[key[1], target] = images.get(target) or QImage()
            while len(self._images) > _IMAGE_CACHE_LIMIT:
                self._images.popitem(last=False)
        if not self._timer.isActive():
            self._start()

    def shutdown(self):
        self._closed = True
        self.reset()
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._pending = None
