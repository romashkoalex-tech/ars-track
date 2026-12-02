"""Run the pinned Video Depth Anything model in the optional pass environment."""

import gc
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camtrack.i18n import Message
from camtrack.worker_messages import run_worker


def _load_frames(paths, size):
    frames = []
    for row, path in enumerate(paths, 1):
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(Message("Не удалось прочитать кадр «{0}».", Path(path).name))
        if bgr.shape[1::-1] != tuple(size):
            raise RuntimeError(Message("Размер изображения «{0}» отличается от размера шота.", Path(path).name))
        scale = min(1., 960 / max(size))
        if scale < 1:
            bgr = cv2.resize(bgr, tuple(max(1, round(edge * scale)) for edge in size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if row == 1 or row == len(paths) or row % 25 == 0:
            print(f"Video Depth Anything · {row} / {len(paths)}", flush=True)
    return np.stack(frames)


def estimate_video_depth(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sys.path.insert(0, manifest["source"])
    from video_depth_anything.video_depth import VideoDepthAnything

    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    weights = torch.load(manifest["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    frames = _load_frames(manifest["frames"], manifest["size"])
    if device == "cuda":
        budget = torch.cuda.mem_get_info()[0] / 2**30
        sizes = (518, 476, 434, 392, 336, 280) if budget >= 10 else (476, 434, 392, 336, 280)
    else:
        sizes = (280,)
    for resolution in sizes:
        print(f"Video Depth Anything · {device.upper()} · {resolution} px", flush=True)
        try:
            with torch.inference_mode():
                disparities, _ = model.infer_video_depth(
                    frames, manifest["fps"], input_size=resolution, device=device, fp32=device == "cpu",
                )
            break
        except torch.OutOfMemoryError:
            if resolution == sizes[-1]:
                raise
        gc.collect()
        torch.cuda.empty_cache()
    np.save(manifest_path.with_name("disparities.npy"), disparities.astype(np.float32, copy=False))
    manifest_path.with_name("inference.json").write_text(
        json.dumps({"input_short_side": resolution, "device": device}), encoding="utf-8",
    )


if __name__ == "__main__":
    run_worker(estimate_video_depth, Path(sys.argv[1]).resolve())
