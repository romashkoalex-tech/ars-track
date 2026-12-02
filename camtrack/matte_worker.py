"""Propagate SAM 2.1 prompts and write full-resolution 16-bit alpha."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camtrack.i18n import Message
from camtrack.matte_prompts import paint_prompt as _paint_prompt, sample_stroke as _sample_stroke
from camtrack.worker_messages import run_worker


def _read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise RuntimeError(Message("Не удалось прочитать кадр «{0}».", Path(path).name))
    return image


def _write_image(path, pixels, parameters):
    ok, buffer = cv2.imencode(path.suffix, pixels, parameters)
    if not ok:
        raise RuntimeError(Message("Не удалось закодировать файл «{0}».", path.name))
    buffer.tofile(path)


def _stage_video(work, frames, width, height):
    images = work / "video"
    images.mkdir()
    ratio = min(1., 1280 / max(width, height))
    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    for index, source in enumerate(map(Path, frames)):
        target = images / f"{index:06d}.jpg"
        if size == (width, height) and source.suffix.lower() in (".jpg", ".jpeg"):
            try:
                os.link(source, target)
                continue
            except OSError:
                pass
        pixels = _read_image(source)
        if pixels.shape[:2] != (height, width):
            raise RuntimeError(Message("Размер изображения «{0}» отличается от размера шота.", source.name))
        if size != (width, height):
            pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
        _write_image(target, pixels, (cv2.IMWRITE_JPEG_QUALITY, 95))
    return images, size


def _refine_alpha(frame, foreground, alpha, edge_width=0):
    from pymatting import estimate_alpha_cf

    height, width = foreground.shape
    radius = edge_width or max(2, round(max(width, height) / 400))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    solid = cv2.erode(foreground, kernel)
    limit = cv2.dilate(foreground, kernel)
    if not solid.any() or limit.all():
        return alpha
    x, y, w, h = cv2.boundingRect(limit)
    rows = slice(max(0, y - radius), min(height, y + h + radius))
    cols = slice(max(0, x - radius), min(width, x + w + radius))
    trimap = .5 * (solid[rows, cols].astype(np.float64) + limit[rows, cols])
    if not (trimap == 0).any():
        return alpha
    rgb = _read_image(frame)[rows, cols, ::-1].astype(np.float64) / 255
    refined = np.zeros_like(alpha)
    refined[rows, cols] = estimate_alpha_cf(rgb, trimap)
    return refined


def _write_alpha(path, frame, logits, size, refine, edge_width):
    raw = logits.float().cpu().numpy()[0, 0]
    if raw.shape[::-1] != tuple(size):
        raw = cv2.resize(raw, tuple(size), interpolation=cv2.INTER_LINEAR)
    alpha = np.clip(raw * .5 + .5, 0, 1)
    if refine:
        alpha = _refine_alpha(frame, (raw > 0).astype(np.uint8), alpha, edge_width)
    pixels = np.rint(np.clip(alpha, 0, 1) * 65535).astype(np.uint16)
    if path.is_file():
        np.maximum(pixels, _read_image(path, cv2.IMREAD_UNCHANGED), out=pixels)
    _write_image(path, pixels, (cv2.IMWRITE_PNG_COMPRESSION, 3))


def _condition(model, state, index, points, strokes, size, stage):
    scale = np.asarray(stage, dtype=np.float32) / size
    point_sets, labels = [], []
    if points:
        original = np.asarray(points, dtype=np.float32)
        point_sets.append((original[:, :2] + .5) * scale)
        labels.extend(original[:, 2])
    brush = None
    for stroke in strokes:
        path = (np.asarray(stroke["points"], dtype=np.float32) + .5) * scale
        if stroke["mode"] == "stroke":
            samples = _sample_stroke(path, max(4., max(stage) / 64))
            point_sets.append(samples)
            labels.extend([int(stroke["positive"])] * len(samples))
        else:
            if brush is None:
                brush = np.zeros(stage[::-1], dtype=np.uint8)
            radius = max(1, round(stroke["radius"] * float(min(scale))))
            _paint_prompt(brush, path, radius, 1 if stroke["positive"] else 2)

    mask = None
    if point_sets and (brush is None or any(labels)):
        _, _, logits = model.add_new_points_or_box(state, frame_idx=index, obj_id=1,
                                                  points=np.concatenate(point_sets).astype(np.float32),
                                                  labels=np.asarray(labels, dtype=np.int32))
        if brush is not None:
            mask = logits[0, 0].float().cpu().numpy() > 0
    if brush is not None:
        if mask is None:
            mask = np.zeros_like(brush, dtype=bool)
            for point_set in point_sets:
                for point in point_set:
                    _paint_prompt(brush, point[None, :], 2, 2)
        mask[brush != 0] = brush[brush != 0] == 1
        model.add_new_mask(state, frame_idx=index, obj_id=1, mask=mask)


def render_matte(manifest_path):
    from sam2.build_sam import build_sam2_video_predictor

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    work = manifest_path.parent
    frames = manifest["frames"]
    width, height = manifest["size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    amp = nullcontext()
    if device == "cuda" and torch.cuda.is_bf16_supported():
        amp = torch.autocast("cuda", dtype=torch.bfloat16)
    print(f"SAM 2.1 Tiny · {device.upper()}", flush=True)
    video, stage = _stage_video(work, frames, width, height)
    model = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", manifest["checkpoint"], device=device, apply_postprocessing=False,
    )
    output = work / "alpha"
    output.mkdir()
    regions = manifest.get("regions")
    if regions is None:
        regions = [{"first": 0, "last": len(frames) - 1, "points": manifest["points"]}]
    output_first, output_last = manifest.get("output_range", (0, len(frames) - 1))
    target_count = sum(max(0, min(output_last, region["last"]) - max(output_first, region["first"]) + 1)
                       for region in regions)
    size = (width, height)
    saved = 0
    with torch.inference_mode(), amp:
        state = model.init_state(
            str(video), offload_video_to_cpu=True, offload_state_to_cpu=True,
            async_loading_frames=True,
        )
        for number, region in enumerate(regions):
            if number:
                model.reset_state(state)
            points, strokes = region["points"], region.get("strokes", {})
            anchors = sorted(int(key) for key in points.keys() | strokes.keys() if points.get(key) or strokes.get(key))
            start = anchors[0]
            for index in anchors:
                key = str(index)
                _condition(model, state, index, points.get(key, ()), strokes.get(key, ()), size, stage)
            directions = [(False, region["last"] - start)]
            if start > region["first"]:
                directions.append((True, start - region["first"]))
            for reverse, steps in directions:
                for index, _, logits in model.propagate_in_video(state, start_frame_idx=start,
                                                                  max_frame_num_to_track=steps, reverse=reverse):
                    if (reverse and index == start) or not output_first <= index <= output_last:
                        continue
                    path = output / f"{manifest['first'] + index:06d}.png"
                    _write_alpha(path, frames[index], logits, size, manifest["refine"], manifest.get("edge_width", 0))
                    saved += 1
                    if saved == 1 or saved % 10 == 0 or saved == target_count:
                        print(f"SAM 2.1 · {saved} / {target_count}", flush=True)

    for index in range(output_first, output_last + 1):
        if not any(region["first"] <= index <= region["last"] for region in regions):
            path = output / f"{manifest['first'] + index:06d}.png"
            _write_image(path, np.zeros(size[::-1], dtype=np.uint16), (cv2.IMWRITE_PNG_COMPRESSION, 3))


if __name__ == "__main__":
    run_worker(render_matte, Path(sys.argv[1]).resolve())
