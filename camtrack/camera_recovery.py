"""Recover missing COLMAP cameras against one measured sparse model."""

from bisect import bisect_left, bisect_right
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sqlite3
import struct
from tempfile import mkdtemp

import cv2
import numpy as np

from .i18n import Message
from .project import check_cancel


_PAIR_BASE = 2**31 - 1
_IMAGE_POSE = struct.Struct("<I7dI")
_POINT2D = np.dtype([("xy", "<f8", 2), ("point", "<i8")])
_RECOVERY_ERRORS = (OSError, ValueError, RuntimeError, sqlite3.Error, cv2.error)
_THUMBNAIL_SIZE = (85, 48)
_MAX_VISUAL_ANCHORS = 512


@dataclass(frozen=True)
class CameraModelRecovery:
    model: Path
    database: Path
    original_names: frozenset[str]
    recovered_names: frozenset[str]
    summary: dict


@dataclass(frozen=True)
class _Image:
    ident: int
    camera_id: int
    pose: tuple
    observations: int


def _exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated COLMAP image record")
    return data


def _images(model):
    path = model / "images.bin"
    length = path.stat().st_size
    images = {}
    with path.open("rb") as stream:
        count, = struct.unpack("<Q", _exact(stream, 8))
        for _ in range(count):
            ident, *pose, camera_id = _IMAGE_POSE.unpack(_exact(stream, _IMAGE_POSE.size))
            name = bytearray()
            while (character := _exact(stream, 1)) != b"\0":
                if len(name) == 4096:
                    raise ValueError("Invalid COLMAP image name")
                name.extend(character)
            name = name.decode("utf-8")
            if not name or name in images or not np.isfinite(pose).all() or not any(pose[:4]):
                raise ValueError("Invalid or duplicate COLMAP camera pose")
            points, = struct.unpack("<Q", _exact(stream, 8))
            if points * _POINT2D.itemsize > length - stream.tell():
                raise ValueError("Truncated COLMAP observations")
            rows = np.frombuffer(_exact(stream, points * _POINT2D.itemsize), dtype=_POINT2D)
            images[name] = _Image(ident, camera_id, tuple(pose), int(np.count_nonzero(rows["point"] != -1)))
        if stream.tell() != length:
            raise ValueError("Unexpected COLMAP image records")
    return images


def _preserved(previous, candidate):
    if previous.keys() - candidate.keys():
        return False
    for name, original in previous.items():
        new = candidate[name]
        if (original.ident, original.camera_id) != (new.ident, new.camera_id):
            return False
        if original.pose == new.pose:
            continue
        a, b = np.asarray(original.pose), np.asarray(new.pose)
        # COLMAP may serialize an equivalent quaternion with the opposite sign.
        if np.dot(a[:4], b[:4]) < 0:
            b[:4] *= -1
        if not np.allclose(a, b, rtol=1e-9, atol=1e-8):
            return False
    return True


def _copy_database(source, destination, cancel):
    with (closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as reader,
          closing(sqlite3.connect(destination)) as writer):
        reader.backup(writer, pages=256, progress=lambda *_: check_cancel(cancel))


def _database_pairs(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
        names = dict(database.execute("SELECT name, image_id FROM images"))
        pairs = {row[0] for row in database.execute("SELECT pair_id FROM two_view_geometries")}
    return names, pairs


def _pair_id(first, second):
    return min(first, second) * _PAIR_BASE + max(first, second)


def _nearby(anchors, index, count):
    start = bisect_left(anchors, index)
    candidates = anchors[max(0, start - count):start + count]
    return sorted(candidates, key=lambda frame: (abs(frame - index), frame))[:count]


def _visual_anchors(anchors, scores, count, spacing):
    result = []
    for position in np.argsort(scores, kind="stable"):
        if not np.isfinite(scores[position]):
            break
        anchor = anchors[position]
        if all(abs(anchor - prior) >= spacing for prior in result):
            result.append(anchor)
            if len(result) == count:
                break
    return result


def _fresh_pairs(names, missing, anchors, ids, seen, thumbnail, *, visual, near, spacing=1, radius=0, cancel=None):
    if not missing or not anchors:
        return []
    # Large shots still get every nearby temporal candidate. A uniform sample
    # of measured views bounds the work for non-local appearance matching.
    bank = anchors
    if visual:
        if len(bank) > _MAX_VISUAL_ANCHORS:
            bank = [bank[i] for i in np.linspace(0, len(bank) - 1, _MAX_VISUAL_ANCHORS, dtype=int)]
        images, masks = (np.stack(values) for values in zip(*(thumbnail(names[index]) for index in bank)))
    pairs = []
    for index in missing:
        check_cancel(cancel)
        name = names[index]
        if visual:
            image, mask = thumbnail(name)
            intersection = masks & mask
            support = intersection.sum(axis=1)
            denominator = support.clip(min=1)
            scores = (np.abs(images - image) * intersection).sum(axis=1) / (255. * denominator)
            scores += .35 * (masks ^ mask).sum(axis=1) / denominator
            scores[support < 48] = np.inf
            visually_close = _visual_anchors(bank, scores, visual, spacing)
        else:
            visually_close = []
        if radius:
            nearby = anchors[bisect_left(anchors, index - radius):bisect_right(anchors, index + radius)]
        else:
            nearby = _nearby(anchors, index, near)
        for anchor in dict.fromkeys((*visually_close, *nearby)):
            target = names[anchor]
            if _pair_id(ids[name], ids[target]) not in seen:
                pairs.append((name, target))
    return pairs


def _summary(original, current, expected, stages):
    return {
        "originally_registered_frames": len(original),
        "recovered_frames": len(current - original),
        "registered_frames": len(current),
        "remaining_missing_frames": len(expected - current),
        "stages": stages,
    }


def recover_native_model(
    *, database, model, frames_dir, names, work_dir, masks_dir, threads, run, match, read_image, progress, cancel,
):
    """Run bounded 2D–3D resection and retain only growing, pose-preserving models."""
    check_cancel(cancel)
    names = tuple(names)
    expected = frozenset(names)
    original_names = frozenset()
    stages = []
    current_model, current_database = model, database
    current_names = original_names
    try:
        original = _images(model)
        original_names = current_names = frozenset(original)
        if not original_names or original_names - expected:
            raise ValueError("The sparse model does not match the requested shot")
        if current_names == expected:
            return CameraModelRecovery(model, database, original_names, frozenset(),
                                       _summary(original_names, current_names, expected, stages))
        calibration = (model / "cameras.bin").read_bytes()
        work_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(prefix="register-gaps-", dir=work_dir))
        database_copy = staging / "features.db"
        _copy_database(database, database_copy, cancel)
        ids, seen = _database_pairs(database_copy)
        if any(ids.get(name) != image.ident for name, image in original.items()):
            raise ValueError("The feature database does not correspond to the sparse model")
    except InterruptedError:
        raise
    except _RECOVERY_ERRORS as error:
        stages.append({"name": "prepare", "status": "failed", "error": str(error)})
        progress(Message("Восстановление поз пропущено · {0}", str(error)))
        return CameraModelRecovery(model, database, original_names, frozenset(),
                                   _summary(original_names, current_names, expected, stages))

    active = original
    available = expected & ids.keys()
    # COLMAP's pair-list format cannot escape whitespace in image names.
    eligible = frozenset(name for name in available if not any(character.isspace() for character in name))
    database_args = ["--database_path", str(database_copy)]
    fixed = ["--Mapper.num_threads", threads, "--Mapper.fix_existing_frames", "1",
             "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
             "--Mapper.ba_refine_extra_params", "0", "--Mapper.ba_refine_sensor_from_rig", "0"]
    strict = [*fixed, "--Mapper.structure_less_registration_fallback", "0",
              "--Mapper.abs_pose_max_error", "4", "--Mapper.abs_pose_min_num_inliers", "30",
              "--Mapper.abs_pose_min_inlier_ratio", ".25", "--Mapper.filter_max_reproj_error", "4"]

    @lru_cache(maxsize=1024)
    def thumbnail(name):
        check_cancel(cancel)
        pixels = read_image(frames_dir / name, cv2.IMREAD_GRAYSCALE)
        pixels = cv2.resize(pixels, _THUMBNAIL_SIZE, interpolation=cv2.INTER_AREA).reshape(-1).astype(np.int16)
        mask_path = masks_dir / (name + ".png") if masks_dir is not None else None
        if mask_path is not None and not mask_path.is_file():
            mask_path = masks_dir / Path(name).with_suffix(".png")
        if mask_path is not None and mask_path.is_file():
            mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE)
            keep = cv2.resize(mask, _THUMBNAIL_SIZE, interpolation=cv2.INTER_AREA).reshape(-1) >= 170
        else:
            keep = np.ones(pixels.shape, dtype=bool)
        return pixels, keep

    def verify(candidate):
        images = _images(candidate)
        if (images.keys() - expected or not _preserved(active, images)
                or (candidate / "cameras.bin").read_bytes() != calibration
                or any(ids.get(name) != image.ident for name, image in images.items())):
            raise ValueError("The recovery changed existing poses, image IDs, or camera calibration")
        return images

    def attempt(stage, *, visual=0, near=0, spacing=1, radius=0, triangulate=False, bootstrap=False):
        nonlocal active, current_model, current_names, current_database
        check_cancel(cancel)
        folder = staging / stage
        state = {"name": stage, "registered_frames": len(active), "added": 0, "pairs": 0}
        stages.append(state)
        try:
            folder.mkdir()
            if visual or near or radius:
                # First use the independently measured map to avoid bootstrapping
                # appearance matching from a newly registered camera.
                anchors = original if bootstrap else {name: image for name, image in active.items()
                                                        if image.observations >= 60}
                anchors = anchors if len(anchors) >= 3 else active
                registered = original if bootstrap else active
                indices = [i for i, name in enumerate(names) if name in eligible and name in anchors]
                targets = [i for i, name in enumerate(names) if name in eligible and name not in registered]
                pairs = _fresh_pairs(names, targets, indices, ids, seen, thumbnail,
                                     visual=visual, near=near, spacing=spacing, radius=radius, cancel=cancel)
                if pairs:
                    pair_list = folder / "pairs.txt"
                    pair_list.write_text("".join(f"{a} {b}\n" for a, b in pairs), encoding="utf-8")
                    state["pairs"] = len(pairs)
                    match(database_args, pair_list, folder)
                    seen.update(_pair_id(ids[a], ids[b]) for a, b in pairs)
                elif not triangulate:
                    state["status"] = "no_new_pairs"
                    return
            source = current_model
            if triangulate:
                source = folder / "triangulated"
                source.mkdir()
                run("point_triangulator", [*database_args, "--image_path", str(frames_dir),
                    "--input_path", str(current_model), "--output_path", str(source), "--clear_points", "0",
                    "--refine_intrinsics", "0", "--Mapper.filter_max_reproj_error", "3", *fixed], folder)
                if verify(source).keys() != active.keys():
                    raise ValueError("Fixed-pose triangulation changed the set of existing cameras")
            output = folder / "registered"
            output.mkdir()
            run("image_registrator", [*database_args, "--input_path", str(source), "--output_path", str(output),
                                     *strict], folder)
            candidate = verify(output)
            added = len(candidate) - len(active)
            if not added:
                state["status"] = "no_growth"
                return
            active, current_model, current_names, current_database = candidate, output, frozenset(candidate), database_copy
            state.update(status="accepted", registered_frames=len(active), added=added)
            progress(Message("Восстановление поз · {0} / {1}", len(active), len(names)))
        except InterruptedError:
            raise
        except _RECOVERY_ERRORS as error:
            state.update(status="failed", error=str(error))
            progress(Message("Этап восстановления поз пропущен · {0}", str(error)))

    progress(Message("Повторная регистрация пропущенных кадров по опорной 3D-модели."))
    attempt("existing_matches")
    if eligible - current_names:
        attempt("visual_pairs", visual=14, near=7, spacing=4, bootstrap=True)
    if available - current_names:
        attempt("triangulate_visual", visual=22, near=22, triangulate=True)
    if available - current_names:
        attempt("triangulate_nearby", radius=30, triangulate=True)
    check_cancel(cancel)
    return CameraModelRecovery(current_model, current_database, original_names, current_names - original_names,
                               _summary(original_names, current_names, expected, stages))
