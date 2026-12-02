"""Run Meta SAM 3.1 Object Multiplex in its own Python/CUDA environment."""

from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camtrack.i18n import Message
from camtrack.matte_prompts import rasterize_strokes, sam31_anchor_points
from camtrack.matte_worker import _read_image, _refine_alpha, _stage_video, _write_image
from camtrack.worker_messages import run_worker


_OBJECT_ID = 1
_CHECKPOINT_SIZE = 3_502_755_717
_INCOMPLETE = "SAM 3.1 вернул неполную последовательность матте."
_CUDA_REQUIRED = "SAM 3.1 требует видеокарту NVIDIA с поддержкой CUDA и BF16."
_VRAM_REQUIRED = "SAM 3.1 не хватило видеопамяти. Закройте другие программы на GPU и повторите расчёт."
_CHECKPOINT_REQUIRED = "Укажите официальный файл весов SAM 3.1 sam3.1_multiplex.pt."


def _build_predictor(checkpoint, text):
    from sam3 import model_builder
    from sam3.model.sam3_multiplex_tracking import Sam3MultiplexTrackingWithInteractivity

    if sys.platform == "win32":
        from sam3.model import decoder
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # Meta pins this decoder to Flash SDPA even with use_fa3=False. Windows
        # PyTorch wheels can lack Flash kernels, so permit the native alternatives.
        def decoder_sdpa(backend):
            return sdpa_kernel([backend, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                                SDPBackend.MATH])

        decoder.sdpa_kernel = decoder_sdpa
    build_tracker = model_builder.build_sam3_multiplex_video_model
    load_merged_weights = Sam3MultiplexTrackingWithInteractivity.load_state_dict

    def build_unloaded_tracker(**kwargs):
        # The merged file uses tracker.model.* and detector.*. Loading it into
        # the standalone tracker first rejects its keys and copies it twice.
        return build_tracker(**{**kwargs, "checkpoint_path": None, "device": "cpu"})

    def load_all_weights(model, weights, *, strict):
        return load_merged_weights(model, weights, strict=True)

    with (patch.object(model_builder, "build_sam3_multiplex_video_model", build_unloaded_tracker),
          patch.object(Sam3MultiplexTrackingWithInteractivity, "load_state_dict", load_all_weights)):
        predictor = model_builder.build_sam3_multiplex_video_predictor(
            checkpoint_path=str(checkpoint), max_num_objects=16 if text else 1,
            use_fa3=False, use_rope_real=False, compile=False, warm_up=False, async_loading_frames=True,
        )
    model = predictor.model
    # The pinned common predictor forwards an extra keyword that the Multiplex
    # model's session initializer doesn't take. The tracker accepts it directly.
    init_session = model.init_state
    if "offload_state_to_cpu" not in inspect.signature(init_session).parameters:
        def init_state(*, offload_state_to_cpu=False, **kwargs):
            return init_session(**kwargs)

        model.init_state = init_state
    init_tracker = model.tracker.init_state

    def init_tracker_state(**kwargs):
        return init_tracker(**{**kwargs, "offload_state_to_cpu": True})

    model.tracker.init_state = init_tracker_state
    tracker = model.tracker.model

    def with_active_masks(update):
        def update_active_masks(*, prev_output, interactive_pix_feat, **kwargs):
            # Meta offloads pred_masks after each update. Restore the one mask
            # being merged to the device of the detector's new observation.
            prev_output["pred_masks"] = prev_output["pred_masks"].to(interactive_pix_feat.device)
            return update(prev_output=prev_output, interactive_pix_feat=interactive_pix_feat, **kwargs)

        return update_active_masks

    tracker.recondition_masks_in_existing_state = with_active_masks(tracker.recondition_masks_in_existing_state)
    tracker.add_new_masks_to_existing_state = with_active_masks(tracker.add_new_masks_to_existing_state)
    if not text:
        build_output = model._build_sam2_output

        def build_point_output(state, frame_idx, refined_obj_id_to_mask=None):
            if refined_obj_id_to_mask:
                # A point-only session has no detector result to merge with.
                # The pinned implementation drops tracked masks without one.
                state["cached_frame_outputs"].setdefault(frame_idx, {})
            return build_output(state, frame_idx, refined_obj_id_to_mask)

        model._build_sam2_output = build_point_output
    # Keep detector activations and full-resolution postprocessing to one frame
    # at a time on an 8 GiB card. Object multiplexing remains enabled.
    model.use_batched_grounding = False
    model.postprocess_batch_size = 1
    return predictor


@contextmanager
def _session(predictor, directory):
    session_id = predictor.handle_request({
        "type": "start_session", "resource_path": str(directory),
        "offload_video_to_cpu": True, "offload_state_to_cpu": True,
    })["session_id"]
    try:
        yield session_id
    finally:
        predictor.handle_request({"type": "close_session", "session_id": session_id})


def _condition_brushes(predictor, session_id, anchors, size, stage):
    # The pinned public add_mask request excludes Multiplex. Its tracker has
    # a mask input for existing objects, which we register with point prompts
    # first. Doing every brush after the clicks also avoids the upstream point
    # API clearing mask-only anchors elsewhere in the sequence.
    model = predictor.model
    state = predictor._get_session(session_id)["state"]
    tracker_states = model._get_sam2_inference_states_by_obj_ids(state, [_OBJECT_ID])
    if len(tracker_states) != 1:
        raise RuntimeError(Message(_INCOMPLETE))
    tracker_state = tracker_states[0]
    for index, (strokes, mask_only) in anchors.items():
        marks = rasterize_strokes(strokes, size, stage)
        cached = state["cached_frame_outputs"].setdefault(index, {})
        original = cached.get(_OBJECT_ID)
        if mask_only or original is None:
            mask = np.zeros(stage[::-1], dtype=np.bool_)
        else:
            mask = original.cpu().numpy().reshape(stage[::-1]).copy()
        mask[marks == 1] = True
        mask[marks == 2] = False
        model._prepare_backbone_feats(state, index, reverse=False)
        _, obj_ids, _, prediction = model.tracker.add_new_masks(
            tracker_state, index, [_OBJECT_ID], torch.from_numpy(mask[None]), reconditioning=True,
        )
        cached[_OBJECT_ID] = prediction[obj_ids.index(_OBJECT_ID)] > 0


def _point_prompts(predictor, session_id, region, size, stage):
    points, strokes = region["points"], region.get("strokes", {})
    anchors = sorted(int(index) for index in points.keys() | strokes.keys()
                     if points.get(index) or strokes.get(index))
    positive_required = "Добавьте положительную подсказку объекта (+) на каждом опорном кадре."
    if not anchors:
        raise ValueError(Message(positive_required))
    brushes = {}
    for index in anchors:
        gestures = strokes.get(str(index), ())
        brush = tuple(stroke for stroke in gestures if stroke["mode"] == "brush")
        xy, labels = sam31_anchor_points(points.get(str(index), ()), gestures, size, stage)
        mask_only = not labels.any()
        if mask_only:
            if not brush:
                raise ValueError(Message(positive_required))
            y, x = np.nonzero(rasterize_strokes(brush, size, stage) == 1)
            if not len(x):
                raise ValueError(Message(positive_required))
            # Register the tracker object. This temporary click contributes no
            # predicted pixels to the final brush-only anchor.
            mid = len(x) // 2
            xy = np.array([[x[mid] + .5, y[mid] + .5]]) / stage
            labels = np.ones(1, dtype=np.int32)
        predictor.handle_request({
            "type": "add_prompt", "session_id": session_id, "frame_index": index,
            "obj_id": _OBJECT_ID, "points": xy.tolist(), "point_labels": labels.tolist(), "rel_coordinates": True,
        })
        if brush:
            brushes[index] = brush, mask_only
    if brushes:
        _condition_brushes(predictor, session_id, brushes, size, stage)
    return anchors[0], brushes


def _mask(response, stage, text):
    outputs = response["outputs"]
    if outputs is None:
        return np.zeros(stage[::-1], dtype=np.bool_)
    masks = np.asarray(outputs["out_binary_masks"], dtype=np.bool_)
    if not text:
        masks = masks[np.asarray(outputs["out_obj_ids"]) == _OBJECT_ID]
    return masks.any(axis=0) if masks.size else np.zeros(stage[::-1], dtype=np.bool_)


def _save_mask(path, frame, foreground, size, refine, edge_width, brush=None):
    if brush and brush[1]:
        alpha = np.zeros(size[::-1], dtype=np.float32)
    else:
        alpha = foreground.astype(np.float32)
        if alpha.shape[::-1] != size:
            alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)
    if brush:
        marks = rasterize_strokes(brush[0], size, size)
        alpha[marks == 1] = 1.
        alpha[marks == 2] = 0.
    if refine:
        alpha = _refine_alpha(frame, (alpha >= .5).astype(np.uint8), alpha, edge_width)
        if brush:
            alpha[marks == 1] = 1.
            alpha[marks == 2] = 0.
    pixels = np.rint(np.clip(alpha, 0, 1) * 65535).astype(np.uint16)
    if path.is_file():
        np.maximum(pixels, _read_image(path, cv2.IMREAD_UNCHANGED), out=pixels)
    _write_image(path, pixels, (cv2.IMWRITE_PNG_COMPRESSION, 3))


def _track(manifest, work, predictor, text):
    frames = manifest["frames"]
    size = tuple(manifest["size"])
    video, stage = _stage_video(work, frames, *size)
    output = work / "alpha"
    output.mkdir()
    first, last = manifest.get("output_range", (0, len(frames) - 1))
    if text:
        regions = [{"first": first, "last": last}]
    else:
        regions = manifest.get("regions")
        if regions is None:
            regions = [{"first": 0, "last": len(frames) - 1, "points": manifest["points"]}]
    expected = set(range(first, last + 1))
    covered = {index for region in regions
               for index in range(max(first, region["first"]), min(last, region["last"]) + 1)}
    written = set()
    total = len(expected)

    def save(index, foreground, brush=None):
        path = output / f"{manifest['first'] + index:06d}.png"
        _save_mask(path, frames[index], foreground, size, manifest["refine"], manifest.get("edge_width", 0), brush)
        if index not in written:
            written.add(index)
            if len(written) == 1 or len(written) % 10 == 0 or len(written) == total:
                print(f"SAM 3.1 · {len(written)} / {total}", flush=True)

    with torch.inference_mode(), _session(predictor, video) as session_id:
        for number, region in enumerate(regions):
            brushes = {}
            if number:
                predictor.handle_request({"type": "reset_session", "session_id": session_id})
            if text:
                index = int(manifest.get("text_frame", first))
                start = min(last, max(first, index))
                predictor.handle_request({
                    "type": "add_prompt", "session_id": session_id, "frame_index": start, "text": text,
                })
            else:
                start, brushes = _point_prompts(predictor, session_id, region, size, stage)
            directions = [("forward", region["last"] - start)]
            if start > region["first"]:
                directions.append(("backward", start - region["first"]))
            for direction, distance in directions:
                for response in predictor.handle_stream_request({
                    "type": "propagate_in_video", "session_id": session_id, "start_frame_index": start,
                    # The detector's bounds include the anchor, while the tracker's
                    # propagation distance counts frames after/before the anchor.
                    "propagation_direction": direction, "max_frame_num_to_track": distance + bool(text),
                    "evict_cached_frame_outputs": True,
                }):
                    index = response["frame_index"]
                    if max(first, region["first"]) <= index <= min(last, region["last"]):
                        save(index, _mask(response, stage, text), brushes.get(index))
    if not covered <= written:
        raise RuntimeError(Message(_INCOMPLETE))
    empty = np.zeros(stage[::-1], dtype=np.bool_)
    for index in sorted(expected - covered):
        save(index, empty)


def render_matte(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    checkpoint = Path(manifest["checkpoint"])
    if not checkpoint.is_file() or checkpoint.stat().st_size != _CHECKPOINT_SIZE:
        raise ValueError(Message(_CHECKPOINT_REQUIRED))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(Message(_CUDA_REQUIRED))
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    text = manifest.get("text_prompt", "").strip()
    print(f"SAM 3.1 · {torch.cuda.get_device_name()}", flush=True)
    try:
        predictor = _build_predictor(checkpoint, text)
        _track(manifest, manifest_path.parent, predictor, text)
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(Message(_VRAM_REQUIRED)) from exc


if __name__ == "__main__":
    run_worker(render_matte, Path(sys.argv[1]).resolve())
