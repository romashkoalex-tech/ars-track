"""Train a Spirula Vulkan scene from the prepared shot and its COLMAP cameras."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from .brush_training import _preview_stats, _write_colmap
from .i18n import Message
from .job_preview import JobFrame
from .splats import _check_cancel, _count_gaussians, _read_image, _run_process, _write_png


def _training_record(native, steps, max_splats):
    try:
        run = json.loads((native / "run.json").read_text(encoding="utf-8"))
        metrics = json.loads((native / "metrics.json").read_text(encoding="utf-8"))
        transform = json.loads((native / "scene_transform.json").read_text(encoding="utf-8"))
        world_from_train = np.asarray(transform["world_from_train"]["matrix_4x4"], dtype=float)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(Message("Движок {0} завершил обучение без результата.", "Spirula")) from error
    if (run.get("status") != "completed" or run.get("final_step") != steps
            or not run.get("final_checkpoint") or metrics.get("num_eval_images") != 1
            or not (native / "native.ply").is_file()
            or not (native / "eval-render-00000.png").is_file()):
        raise RuntimeError(Message("Движок {0} завершил обучение без результата.", "Spirula"))
    if run.get("backend") != "vulkan":
        raise RuntimeError(Message("Установите сборку Spirula с Vulkan."))
    if world_from_train.shape != (4, 4) or not np.allclose(world_from_train, np.eye(4), rtol=0, atol=1e-8):
        raise RuntimeError(Message("Spirula изменила мировую систему координат сцены."))
    if _count_gaussians(native / "native.ply") > max_splats:
        raise RuntimeError(Message("Движок {0} превысил заданный лимит гауссиан.", "Spirula"))
    return run, metrics


def _encode_sky_segments(dataset, views, cancel):
    has_sky = False
    for frame in views:
        if not frame.get("sky"):
            continue
        _check_cancel(cancel)
        sky = _read_image(dataset / frame["sky"], cv2.IMREAD_GRAYSCALE) > 127
        path = dataset / frame["mask"]
        keep = _read_image(path, cv2.IMREAD_GRAYSCALE)
        # Spirula assigns 0 to ignored pixels, 128 to empty space and 255 to the subject.
        keep[sky] = 128
        _write_png(path, keep)
        has_sky = True
    return has_sky


def train_spirula(executable, dataset, views, rendered, log, *, steps, max_splats, max_side, preset,
                  representation, progress, cancel, live) -> dict:
    """Publish the finished PLY and the render of the central held-out camera."""
    _check_cancel(cancel)
    _write_colmap(dataset, views, cancel)
    has_sky = _encode_sky_segments(dataset, views, cancel)
    frame = views[len(views) // 2]
    # The staged dataset names the central view first, and Spirula's COLMAP
    # parser sorts by filename before holding out camera zero.
    if frame["image"] != min(view["image"] for view in views):
        raise RuntimeError(Message("Не удалось выделить контрольный кадр для Spirula."))
    native = rendered / "native"
    degree = 1 if preset == "preview" else 3
    command = [
        str(executable), "train", "3dgs", "--lang", "en", "--data", str(dataset), "--data-format", "colmap",
        "--device", os.environ.get("SPIRULA_DEVICE", "").strip() or "auto",
        "--primitive", representation, "--num-iterations", str(steps), "--cap-max", str(max_splats),
        "--max-resolution", str(max_side), "--sh-degree", str(degree),
        "--output-dir-prefix", str(rendered), "--output-dir-name", native.name,
        "--scene-center", "none", "--export-y-up", "0", "--calib-correction", "off", "--use-calib-warp", "0",
        "--mask-mode", "segment_and_ignore" if has_sky else "ignore",
        "--seed-pointcloud", "sparse", "--random-init", "never", "--min-init-fraction", "0",
        "--refine-start-iter", str(min(500, max(1, steps // 6))),
        "--refine-every", str(min(100, max(10, steps // 12))),
        "--refine-stop-num-iter", str(min(2500, max(1, steps // 5))),
        "--refine-stop-iter", str(min(14000, max(1, steps * 4 // 5))),
        "--eval-mode", "interval", "--eval-interval", str(len(views)), "--save-eval-images", "1", "--eval-lpips", "0",
        "--disable-viewer", "1", "--steps-per-save", "-1", "--save-only-latest-checkpoint", "1",
    ]
    if has_sky:
        command += ["--preserve-background", "0"]
    _run_process(command, log.parent, log, cancel, progress)
    _check_cancel(cancel)
    run, metrics = _training_record(native, steps, max_splats)
    preview = rendered / "preview.png"
    stats = _preview_stats(dataset, frame, native / "eval-render-00000.png", preview,
                           mask_threshold=250 if has_sky else 127)
    _check_cancel(cancel)
    (native / "native.ply").replace(rendered / "scene.ply")
    if live is not None:
        live(JobFrame(frame["plate_index"], Message("Spirula · шаг {0}/{1}", steps, steps), png=preview.read_bytes()))
    return {
        "backend_version": run["spirula_version"], "device": run["device"],
        "graphics_api": "Vulkan",
        "rasterize_mode": "classic", "sh_degree": degree,
        "training_time_s": run["training_time_s"], "engine_vram_mib": metrics["engine_vram"], **stats,
        "training_frames": [view["index"] for view in views if view is not frame],
        "training_views_available": len(views) - 1,
    }
