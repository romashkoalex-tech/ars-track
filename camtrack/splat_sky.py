"""Prepare conservative sky masks and count their support in the solved tracks."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from uuid import uuid4

import cv2
import numpy as np

from .i18n import Message
from .matte_edit import _motion_map
from .project import check_cancel
from .sky_segmentation import SKY_MODEL_ID, load_sky_segmenter


SKY_MASK_REVISION = 1
_PROXY_SIDE = 640
_CONFIDENT_SKY = 140  # Probability thresholds scaled to 0–255.
_POSSIBLE_SKY = 110
_MAX_TEMPORAL_GAP = 4
_EDGE_GUARD = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


@dataclass(frozen=True)
class _Plate:
    frame: dict
    image: np.ndarray
    probability: np.ndarray
    luma: np.ndarray

    @property
    def index(self):
        return self.frame.get("plate_index", self.frame["index"])


def _proxy(image):
    h, w = image.shape[:2]
    scale = min(1., _PROXY_SIDE / max(h, w))
    return image if scale == 1. else cv2.resize(
        image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA,
    )


def _cache_entry(path, stamp, cache):
    if cache is None:
        return None
    key = f"{SKY_MODEL_ID}\0{_PROXY_SIDE}\0{path.name}\0{stamp.st_size}\0{stamp.st_mtime_ns}"
    return cache / f"{sha256(key.encode('utf-8')).hexdigest()}.png"


def _cached_probability(path, shape):
    if path is not None and path.is_file():
        try:
            raw = np.fromfile(path, dtype=np.uint8)
        except FileNotFoundError:
            return None
        pixels = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
        if pixels is not None and pixels.shape == shape:
            return pixels
    return None


def _publish_probability(path, pixels):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid4().hex}.png")
    try:
        ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if ok:
            data.tofile(temporary)
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _neighbor_probability(plate, neighbor, flow):
    before, after = plate.luma, neighbor.luma
    forward = flow.calc(before, after, None)
    backward = flow.calc(after, before, None)
    x, y, reliable = _motion_map(before, after, forward, backward)
    probability = cv2.remap(neighbor.probability, x, y, cv2.INTER_LINEAR)
    return probability, reliable


def _sky_mask(plate, previous, following):
    probability = plate.probability
    if (previous is not None and following is not None and min(probability.shape) >= 16
            and previous.luma.shape == probability.shape == following.luma.shape
            and 0 < plate.index - previous.index <= _MAX_TEMPORAL_GAP
            and 0 < following.index - plate.index <= _MAX_TEMPORAL_GAP):
        possible = (probability >= _POSSIBLE_SKY).astype(np.uint8)
        edge = cv2.morphologyEx(possible, cv2.MORPH_GRADIENT, _EDGE_GUARD).astype(bool)
        if edge.any():
            flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            before, valid_before = _neighbor_probability(plate, previous, flow)
            after, valid_after = _neighbor_probability(plate, following, flow)
            agree = cv2.absdiff(before, after) <= 40
            supported = edge & agree & valid_before & valid_after & (probability >= 102)
            median = np.clip(probability, np.minimum(before, after), np.maximum(before, after))
            probability = np.where(supported, median, probability)
    confident = probability >= _CONFIDENT_SKY
    if not confident.any():
        return np.zeros(probability.shape, dtype=np.uint8)
    possible = (probability >= _POSSIBLE_SKY).astype(np.uint8)
    count, labels = cv2.connectedComponents(possible, connectivity=8)
    selected = np.zeros(count, dtype=np.uint8)
    selected[labels[confident]] = 1
    sky = selected[labels]
    # Preserve a strip on the sky side of the boundary for roofs and fine silhouettes.
    return cv2.erode(sky, _EDGE_GUARD, borderType=cv2.BORDER_REPLICATE)


def label_sky(plates, cache, cancel):
    def read_plates():
        segment = None
        for frame, path, image, stamp in plates:
            check_cancel(cancel)
            proxy = _proxy(image)
            entry = _cache_entry(path, stamp, cache)
            probability = _cached_probability(entry, proxy.shape[:2])
            if probability is None:
                if segment is None:
                    segment = load_sky_segmenter()
                values = segment(proxy)
                if values.shape != proxy.shape[:2] or not np.isfinite(values).all():
                    raise RuntimeError(Message("Модель вернула некорректную маску неба."))
                probability = np.rint(values.clip(0, 1) * 255).astype(np.uint8)
                check_cancel(cancel)
                _publish_probability(entry, probability)
            yield _Plate(frame, image, probability, cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY))

    rows = iter(read_plates())
    previous, current = None, next(rows, None)
    for following in rows:
        check_cancel(cancel)
        yield current.frame, current.image, _sky_mask(current, previous, following)
        previous, current = current, following
    if current is not None:
        check_cancel(cancel)
        yield current.frame, current.image, _sky_mask(current, previous, None)


class SkyObservations:
    def __init__(self):
        self.observed = Counter()
        self.in_sky = Counter()

    def add(self, frame, camera, mask):
        observations = frame.get("observations")
        if not observations:
            return
        rows = np.asarray(observations, dtype=np.float64)[:, :3]
        rows = rows[np.isfinite(rows).all(axis=1)]
        size = np.array(mask.shape[::-1])
        coordinates = rows[:, 1:3] * (size / [camera["width"], camera["height"]])
        visible = ((coordinates >= 0) & (coordinates < size)).all(axis=1)
        x, y = coordinates[visible].astype(np.intp).T
        ids = rows[visible, 0].astype(np.int64)
        self.observed.update(ids)
        self.in_sky.update(ids[mask[y, x] != 0])

    def rejected(self):
        return {point for point, positive in self.in_sky.items()
                if positive >= 2 and 5 * positive >= 4 * self.observed[point]}
