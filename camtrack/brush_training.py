"""Adapt the prepared shot to Brush's COLMAP command-line interface."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re

import cv2
import numpy as np

from .i18n import Message
from .job_preview import JobFrame
from .splats import _check_cancel, _read_image, _run_process, _write_png


def _numbers(values) -> str:
    return " ".join(format(float(value), ".15g") for value in values)


def _quaternion(rotation: np.ndarray) -> np.ndarray:
    vector = cv2.Rodrigues(rotation)[0].ravel()
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.array([1., 0., 0., 0.])
    return np.r_[np.cos(angle / 2), vector * (np.sin(angle / 2) / angle)]


def _write_colmap(dataset: Path, views: list[dict], cancel) -> None:
    sparse = dataset / "sparse" / "0"
    sparse.mkdir(parents=True)
    cameras, images = [], []
    camera_ids = {}
    for image_id, frame in enumerate(sorted(views, key=lambda view: view["image"]), 1):
        _check_cancel(cancel)
        width, height = frame["size"]
        matrix = frame["intrinsics"]
        params = (matrix[0][0], matrix[1][1], matrix[0][2], matrix[1][2])
        key = (width, height, *params)
        if key not in camera_ids:
            camera_id = len(cameras) + 1
            camera_ids[key] = camera_id
            cameras.append(f"{camera_id} PINHOLE {width} {height} {_numbers(params)}\n")
        transform = np.asarray(frame["world_to_camera"], dtype=np.float64)
        pose = _numbers(np.r_[_quaternion(transform[:3, :3]), transform[:3, 3]])
        images.append(f'{image_id} {pose} {camera_ids[key]} {Path(frame["image"]).name}\n\n')
    (sparse / "cameras.txt").write_text("".join(cameras), encoding="utf-8")
    (sparse / "images.txt").write_text("".join(images), encoding="utf-8")
    with np.load(dataset / "initial.npz", allow_pickle=False) as cloud:
        xyz, rgb = cloud["xyz"], cloud["rgb"]
    with (sparse / "points3D.txt").open("w", encoding="utf-8") as points:
        for row, (position, color) in enumerate(zip(xyz, rgb, strict=True), 1):
            if row % 4096 == 1:
                _check_cancel(cancel)
            points.write(f"{row} {_numbers(position)} {color[0]} {color[1]} {color[2]} 0\n")


def _live_preview(rendered, name, index, steps, live):
    last = 0

    def observe():
        nonlocal last
        try:
            periods = (path.name.removeprefix("eval_") for path in rendered.glob("eval_*"))
            ready = [int(period) for period in periods if period.isdecimal() and last < int(period) <= steps]
            if not ready:
                return
            step = max(ready)
            data = (rendered / f"eval_{step}" / name).read_bytes()
        except OSError:
            return
        if data.endswith(b"IEND\xaeB\x60\x82"):
            last = step
            live(JobFrame(index, Message("Brush · шаг {0}/{1}", step, steps), png=data))

    return observe


def _preview_stats(dataset, frame, source, destination, *, mask_threshold=127) -> dict:
    target = _read_image(dataset / frame["image"], cv2.IMREAD_COLOR)
    rendered = _read_image(source, cv2.IMREAD_COLOR)
    if target.shape != rendered.shape:
        raise RuntimeError(Message("Рендерер вернул изображение неожиданного размера."))
    height, width = rendered.shape[:2]
    mask = _read_image(dataset / frame["mask"], cv2.IMREAD_GRAYSCALE) > mask_threshold if frame["mask"] else None
    if max(width, height) > 1280:
        factor = 1280 / max(width, height)
        width, height = max(1, round(width * factor)), max(1, round(height * factor))
        size = width, height
        rendered = cv2.resize(rendered, size, interpolation=cv2.INTER_AREA)
        target = cv2.resize(target, size, interpolation=cv2.INTER_AREA)
        if mask is not None:
            coverage = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
            mask = coverage > .999
            if not mask.any():
                mask = coverage > 0
    _write_png(destination, rendered)
    error = (rendered.astype(np.float32) - target.astype(np.float32)) / 255
    mean_square = float(np.square(error if mask is None else error[mask]).mean())
    return {"preview_frame": frame["plate_index"], "preview_is_holdout": True, "preview_resolution": [width, height],
            "preview_psnr": round(-10 * math.log10(max(mean_square, 1e-10)), 3)}


def _device_details(log: Path) -> dict:
    pattern = re.compile(r'Using adapter AdapterInfo \{ name: "([^"]+)", vendor: (\d+),.*?backend: (\w+)')
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if match := pattern.search(line):
                return {"device": match[1], "device_vendor": int(match[2]), "graphics_api": match[3]}
    return {}


def train_brush(executable, dataset, views, rendered, log, *, steps, max_splats, max_side, preset,
                progress, cancel, live) -> dict:
    _write_colmap(dataset, views, cancel)
    frame = views[len(views) // 2]
    name = Path(frame["image"]).name
    version_log = log.with_name("brush-version.log")
    _run_process([str(executable), "--version"], log.parent, version_log, cancel, timeout=10)
    version = version_log.read_text(encoding="utf-8", errors="replace").strip().rsplit(" ", 1)[-1]
    degree = 1 if preset == "preview" else 3
    evaluate_every = max(1, (steps + 7) // 8) if live is not None else steps
    command = [
        str(executable), str(dataset), "--total-steps", str(steps), "--max-splats", str(max_splats),
        "--max-resolution", str(max_side), "--sh-degree", str(degree),
        "--refine-every", str(min(150, max(10, steps // 4))),
        "--growth-stop-iter", str(max(1, steps * 4 // 5)),
        "--eval-split-every", str(len(views)), "--eval-every", str(evaluate_every), "--eval-save-to-disk",
        "--export-every", str(steps), "--export-path", str(rendered), "--export-name", "scene.ply",
    ]
    env = {**os.environ, "RUST_LOG": "brush_cli=info,brush_process=info,cubecl_wgpu::runtime=info"}
    observer = _live_preview(rendered, name, frame["plate_index"], steps, live) if live is not None else None
    _run_process(command, log.parent, log, cancel, progress, env, observe=observer)
    preview = rendered / f"eval_{steps}" / name
    if not preview.is_file() or not (rendered / "scene.ply").is_file():
        raise RuntimeError(Message("Движок {0} завершил обучение без результата.", "Brush"))
    return {
        "backend_version": version, "rasterize_mode": "classic", "sh_degree": degree,
        **_device_details(log),
        **_preview_stats(dataset, frame, preview, rendered / "preview.png"),
        "training_frames": [view["index"] for view in views if view is not frame],
        "training_views_available": len(views) - 1,
    }
