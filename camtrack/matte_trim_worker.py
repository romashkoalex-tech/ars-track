"""Refine painted trimap regions using the optional PyMatting runtime."""

from pathlib import Path
import json
import sys

import cv2
import numpy as np

# Windows embedded Python can exclude the script directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camtrack.i18n import Message
from camtrack.worker_messages import run_worker
from camtrack.matte_edit import (
    BACKGROUND, FOREGROUND, UNKNOWN, BrushStroke, brush_labels, read_alpha, write_alpha,
)


def refine_trimap(plate, alpha, strokes):
    from pymatting import estimate_alpha_cf

    if plate.shape[:2] != alpha.shape:
        raise ValueError(Message("Размеры футажа и альфы различаются."))
    labels = brush_labels(alpha.shape, strokes)
    unknown = labels == UNKNOWN
    if not unknown.any():
        raise ValueError(Message("Отметьте край кистью уточнения."))
    trimap = (alpha >= 32768).astype(np.float32)
    trimap[labels == FOREGROUND] = 1.
    trimap[labels == BACKGROUND] = 0.
    trimap[unknown] = .5
    x, y, width, height = cv2.boundingRect(unknown.astype(np.uint8))
    # Closed-form matting allocates a sparse matrix proportional to the crop.
    # Bounded crops keep full-resolution, widely separated marks practical.
    core, halo = 448, 40
    accumulated = np.zeros((height, width), np.float32)
    weights = np.zeros_like(accumulated)
    solved = 0
    frame_height, frame_width = alpha.shape
    for top in range(y, y + height, core):
        for left in range(x, x + width, core):
            right, bottom = min(x + width, left + core), min(y + height, top + core)
            if not unknown[top:bottom, left:right].any():
                continue
            x0, x1 = max(0, left - halo), min(frame_width, right + halo)
            y0, y1 = max(0, top - halo), min(frame_height, bottom + halo)
            local = trimap[y0:y1, x0:x1].astype(np.float64)
            if not ((local == 1).any() and (local == 0).any()):
                continue
            rgb = plate[y0:y1, x0:x1, ::-1].astype(np.float64) / 255
            estimate = estimate_alpha_cf(rgb, local).astype(np.float32)
            apply_x0, apply_x1 = max(x, left - halo // 2), min(x + width, right + halo // 2)
            apply_y0, apply_y1 = max(y, top - halo // 2), min(y + height, bottom + halo // 2)
            out_rows, out_cols = slice(apply_y0 - y, apply_y1 - y), slice(apply_x0 - x, apply_x1 - x)
            source_rows = slice(apply_y0 - y0, apply_y1 - y0)
            source_cols = slice(apply_x0 - x0, apply_x1 - x0)
            xs = np.arange(apply_x0, apply_x1)
            ys = np.arange(apply_y0, apply_y1)
            fade_x = np.clip(1 - np.maximum(left - xs, xs - right + 1) / (halo / 2 + 1), 0, 1)
            fade_y = np.clip(1 - np.maximum(top - ys, ys - bottom + 1) / (halo / 2 + 1), 0, 1)
            fade = (fade_y[:, None] * fade_x[None, :]).astype(np.float32)
            accumulated[out_rows, out_cols] += estimate[source_rows, source_cols] * fade
            weights[out_rows, out_cols] += fade
            solved += 1
    if not solved:
        raise ValueError(Message("Проведите кистью по видимому краю или отметьте рядом объект и фон."))
    result = alpha.copy()
    target = result[y:y + height, x:x + width]
    valid = (weights > 0) & unknown[y:y + height, x:x + width]
    target[valid] = np.rint((accumulated[valid] / weights[valid]) * 65535).astype(np.uint16)
    print(f"PyMatting · {np.count_nonzero(valid)} / {np.count_nonzero(unknown)} px", flush=True)
    return result


def main(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plate_path = Path(manifest["plate"])
    plate = cv2.imdecode(np.fromfile(plate_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if plate is None:
        raise RuntimeError(Message("Не удалось прочитать кадр «{0}».", plate_path.name))
    alpha = read_alpha(Path(manifest["alpha"]))
    strokes = [BrushStroke(row["kind"], row["radius"], tuple(tuple(xy) for xy in row["points"]))
               for row in manifest["strokes"]]
    write_alpha(Path(manifest["output"]), refine_trimap(plate, alpha, strokes))


if __name__ == "__main__":
    run_worker(main, Path(sys.argv[1]))
