"""Run a native COLMAP camera solve and load its calibration and observations."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import struct
import subprocess
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event, Thread
import time
from typing import Callable

import cv2
import numpy as np

from .camera_recovery import CameraModelRecovery, recover_native_model
from .i18n import Message
from .initial_pair import find_forward_pairs, forward_keyframes, write_registration_pairs, write_seed_poses
from .job_preview import ColmapPreview, frame_preview
from .preview import (
    DEFAULT_QUALITY, PREVIEW_LEVELS, PreviewQuality, preview_keyframes, seed_frame_names, track_intermediate_frames,
)


Progress = Callable[[str], None]

CAMERA_MODELS = (
    "SIMPLE_RADIAL", "RADIAL", "SIMPLE_PINHOLE", "PINHOLE", "OPENCV", "FULL_OPENCV",
)

# A shared focal length followed by cx, cy and up to two radial coefficients.
_SINGLE_FOCAL = {"SIMPLE_PINHOLE": 0, "SIMPLE_RADIAL": 1, "RADIAL": 2}
_DUAL_FOCAL = {"PINHOLE": 0, "OPENCV": 4, "FULL_OPENCV": 8}


@dataclass(frozen=True)
class TrackingOverrides:
    """Positive values override the COLMAP defaults or selected preview preset."""

    max_features: int = 0
    max_matches: int = 0
    match_overlap: int = 0
    sift_peak_threshold: float = 0.
    sift_match_ratio: float = 0.
    guided_matching: bool = False

    def record(self) -> dict:
        return {key: value for key, value in asdict(self).items() if value}


class _CommandError(RuntimeError):
    def __init__(self, stage: str, code: int, tail: list[str], log_path: Path):
        self.stage = stage
        self.tail = "\n".join(tail[-8:])
        super().__init__(Message("COLMAP {0} завершился с кодом {1}.\n{2}\nЖурнал — {3}", stage, code, self.tail, log_path))


class _InsufficientModel(RuntimeError):
    """The reconstruction lacked geometrically supported cameras."""


def _check_cancel(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise InterruptedError(Message("Расчёт камеры отменён."))


def _colmap_executable(path: Path) -> tuple[Path, dict[str, str]]:
    path = path.expanduser().resolve()
    root = path.parent
    if path.suffix.lower() in {".bat", ".cmd"}:
        # Launch the executable from the official distribution directly. This
        # keeps clip and project paths out of cmd.exe's expansion rules.
        candidates = [root / "bin" / "colmap.exe", root / "colmap.exe"]
        exe = next((candidate for candidate in candidates if candidate.is_file()), None)
        if exe is None:
            raise RuntimeError(Message("Рядом с {0} не найден colmap.exe. Укажи путь к исполняемому файлу.", path.name))
    else:
        exe = path
        if exe.parent.name.lower() == "bin":
            root = exe.parent.parent
    if not exe.is_file():
        raise RuntimeError(Message("Не найден исполняемый файл COLMAP — {0}", exe))

    env = os.environ.copy()
    search_paths = [exe.parent, root, root / "lib"]
    env["PATH"] = os.pathsep.join([*(str(p) for p in search_paths), env.get("PATH", "")])
    plugins = root / "plugins"
    if plugins.is_dir():
        env["QT_PLUGIN_PATH"] = str(plugins)
    return exe, env


def _colmap_progress(line):
    if match := re.search(r"\b(Processed file|Processing image) \[(\d+)/(\d+)\]", line):
        title = "Поиск SIFT-точек · кадр {0} из {1}" if match[1] == "Processed file" else "Сопоставление · кадр {0} из {1}"
        return Message(title, match[2], match[3])
    if match := re.search(r"Registering image #(\d+) \(num_reg_frames=(\d+)\)", line):
        return Message("Регистрация изображения №{0} · решено поз: {1}", match[1], match[2])
    if "Global bundle adjustment" in line:
        return Message("Глобальное уточнение поз COLMAP…")
    return None


def _registration_progress(progress, target):
    def update(message):
        if isinstance(message, Message) and message.source == "Регистрация изображения №{0} · решено поз: {1}":
            progress(Message("Регистрация COLMAP · {0} / {1}", int(message.values[1]), target))
        else:
            progress(message)
    return update


def _run_colmap(
    tool: tuple[Path, dict[str, str]],
    stage: str,
    args: list[str],
    run_dir: Path,
    progress: Progress,
    cancel: Event | None,
    *,
    observe=None,
) -> None:
    _check_cancel(cancel)
    exe, env = tool
    log_path = run_dir / f"{stage}.log"
    lines: Queue[str] = Queue()
    try:
        process = subprocess.Popen(
            [str(exe), stage, *args],
            cwd=exe.parent,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        raise RuntimeError(Message("Не удалось запустить COLMAP — {0}", exc)) from exc

    def read_output() -> None:
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                lines.put(line.rstrip())

    reader = Thread(target=read_output, daemon=True)
    reader.start()
    tail: list[str] = []
    last_update = 0.0
    next_preview = 0.
    try:
        with log_path.open("w", encoding="utf-8") as log:
            while reader.is_alive() or not lines.empty() or process.poll() is None:
                _check_cancel(cancel)
                if observe and time.monotonic() >= next_preview:
                    observe()
                    next_preview = time.monotonic() + .35
                try:
                    line = lines.get(timeout=0.1)
                except Empty:
                    continue
                log.write(line + "\n")
                if not line:
                    continue
                tail.append(line)
                if len(tail) > 16:
                    tail.pop(0)
                now = time.monotonic()
                if now - last_update >= 1.0:
                    update = _colmap_progress(line)
                    if update is not None:
                        progress(update)
                        last_update = now
        code = process.wait()
        _check_cancel(cancel)
        if observe:
            observe()
        if code:
            raise _CommandError(stage, code, tail, log_path)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        reader.join(timeout=1)


def _read_image(path: Path, mode: int) -> np.ndarray:
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, mode) if encoded.size else None
    except (OSError, cv2.error) as exc:
        raise RuntimeError(Message("Не удалось прочитать изображение — {0}", path)) from exc
    if image is None:
        raise RuntimeError(Message("Не удалось прочитать изображение — {0}", path))
    return image


def _prepare_masks(
    frames: list[dict],
    run_dir: Path,
    size: tuple[int, int],
    masks_dir: Path | None,
    ignored_tracks: set[int] | None,
    previous: dict | None,
    cancel: Event | None,
    excluded_observations: dict[str, list[list[float]]] | None = None,
) -> Path | None:
    if masks_dir is not None and not masks_dir.is_dir():
        raise RuntimeError(Message("Не найдена папка масок — {0}", masks_dir))
    width, height = size
    scale_x, scale_y = 1.0, 1.0
    selected_names = {frame["file_name"] for frame in frames}
    rejected = {
        name: list(points) for name, points in (excluded_observations or {}).items()
        if name in selected_names and points
    }
    if ignored_tracks:
        if previous is None:
            raise RuntimeError(Message("Сначала рассчитай камеру, чтобы исключить отдельные треки."))
        old_width, old_height = previous["image_size"]
        scale_x, scale_y = width / old_width, height / old_height
        for frame in previous["frames"]:
            if frame["file_name"] not in selected_names:
                continue
            coordinates = [(x * scale_x, y * scale_y) for point_id, x, y, _ in frame["observations"]
                           if point_id in ignored_tracks]
            if coordinates:
                rejected.setdefault(frame["file_name"], []).extend(coordinates)

    mask_paths = {}
    if masks_dir is not None:
        for frame in frames:
            name = frame["file_name"]
            mask = masks_dir / (name + ".png")
            alternative = masks_dir / Path(name).with_suffix(".png")
            if mask.is_file():
                mask_paths[name] = mask
            elif alternative.is_file():
                mask_paths[name] = alternative
    if not rejected and not mask_paths:
        return None

    radius = max(6, round(max(width, height) / 240))
    combined = run_dir / "masks"
    combined.mkdir()
    # Once masking is enabled COLMAP requires a mask for every input frame.
    blank = np.full((height, width), 255, dtype=np.uint8)
    _, blank_encoded = cv2.imencode(".png", blank)
    blank_png = blank_encoded.tobytes()
    for frame in frames:
        _check_cancel(cancel)
        name = frame["file_name"]
        target = combined / (name + ".png")
        original = mask_paths.get(name)
        excluded = rejected.get(name, [])
        if original is None and not excluded:
            target.write_bytes(blank_png)
            continue
        if original is not None:
            mask = _read_image(original, cv2.IMREAD_GRAYSCALE)
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        else:
            mask = blank.copy()
        for x, y in excluded:
            # COLMAP measures from pixel corners. OpenCV's pixel centers are integers.
            center = (math.floor(x), math.floor(y))
            cv2.circle(mask, center, radius, 0, thickness=-1)
        ok, encoded = cv2.imencode(".png", mask)
        if not ok:
            raise RuntimeError(Message("Не удалось сохранить маску для {0}.", name))
        encoded.tofile(target)
    return combined


def _camera_parameters(model: str, width: int, height: int, focal: float) -> list[float]:
    if model in _SINGLE_FOCAL:
        focal_values = [focal]
        distortion_count = _SINGLE_FOCAL[model]
    else:
        focal_values = [focal, focal]
        distortion_count = _DUAL_FOCAL[model]
    return [*focal_values, width / 2, height / 2, *([0.0] * distortion_count)]


def _solve_model(
    tool: tuple[Path, dict[str, str]],
    frames_dir: Path,
    names_path: Path,
    run_dir: Path,
    size: tuple[int, int],
    names: list[str],
    *,
    use_gpu: bool,
    camera_model: str,
    focal_px: float | None,
    masks_dir: Path | None,
    feature_max_size: int | None,
    quality: PreviewQuality | None,
    seed_frames: list[str] | None = None,
    initial_focal_factor: float | None = None,
    tracking_overrides: TrackingOverrides | None = None,
    progress: Progress,
    cancel: Event | None,
    colmap_preview=None,
) -> tuple[Path, Path, dict]:
    run_dir.mkdir()
    frame_count = len(names)
    database_path = run_dir / "features.db"
    database = ["--database_path", str(database_path)]
    images = ["--image_path", str(frames_dir)]
    gpu_flag = "1" if use_gpu else "0"
    threads = str(min(os.cpu_count() or 4, 8))
    width, height = size
    overrides = tracking_overrides or TrackingOverrides()

    progress(Message("Поиск опорных точек SIFT ({0}).", 'GPU' if use_gpu else 'CPU'))
    extraction = [
        *database, *images, "--image_list_path", str(names_path),
        "--ImageReader.single_camera", "1", "--ImageReader.camera_model", camera_model,
        "--FeatureExtraction.use_gpu", gpu_flag,
        "--FeatureExtraction.num_threads", threads,
        "--FeatureExtraction.max_image_size", str(feature_max_size or max(size)),
    ]
    if focal_px is not None:
        parameters = _camera_parameters(camera_model, width, height, focal_px)
        extraction += ["--ImageReader.camera_params", ",".join(str(p) for p in parameters)]
    elif initial_focal_factor is not None:
        extraction += ["--ImageReader.default_focal_length_factor", str(initial_focal_factor)]
    if masks_dir is not None:
        extraction += ["--ImageReader.mask_path", str(masks_dir)]
    feature_count = overrides.max_features or (quality.features if quality else 0)
    if feature_count:
        extraction += ["--SiftExtraction.max_num_features", str(feature_count)]
    if overrides.sift_peak_threshold:
        extraction += ["--SiftExtraction.peak_threshold", str(overrides.sift_peak_threshold)]
    feature_preview = {"observe": lambda: colmap_preview.features(database_path)} if colmap_preview else {}
    _run_colmap(tool, "feature_extractor", extraction, run_dir, progress, cancel, **feature_preview)

    progress(Message("Сопоставление точек между кадрами."))
    matcher = ["--FeatureMatching.use_gpu", gpu_flag, "--FeatureMatching.num_threads", threads]
    match_count = overrides.max_matches or (max(4096, quality.features) if quality else 0)
    if match_count:
        matcher += ["--FeatureMatching.max_num_matches", str(match_count)]
    if overrides.sift_match_ratio:
        matcher += ["--SiftMatching.max_ratio", str(overrides.sift_match_ratio)]
    if overrides.guided_matching:
        matcher += ["--FeatureMatching.guided_matching", "1"]
    overlap = min(overrides.match_overlap or (quality.overlap if quality else 14), frame_count - 1)
    matching = [*database, *matcher, "--SequentialMatching.overlap", str(overlap)]
    _run_colmap(tool, "sequential_matcher", matching, run_dir, progress, cancel)

    mapping = [
        *database, *images,
        "--Mapper.ba_refine_focal_length", "1" if focal_px is None else "0",
        "--Mapper.num_threads", threads,
        "--Mapper.min_model_size", str(min(10, frame_count)),
    ]
    if initial_focal_factor is not None:
        mapping += ["--Mapper.random_seed", "0"]
    progress(Message("Проверяю параллакс между разнесёнными по времени кадрами."))
    seeds = find_forward_pairs(database_path, names, lambda: _check_cancel(cancel))
    best_model, best_count, initialization = None, 0, {}
    preview_args = {"colmap_preview": colmap_preview, "frame_count": frame_count} if colmap_preview else {}
    for attempt, seed in enumerate(seeds):
        folder = "forward" if attempt == 0 else f"forward-{attempt + 1}"
        model, count = _map_forward(
            tool, database, matcher, mapping, run_dir / folder, names, seed,
            threads, focal_px is None, progress, cancel,
            **({"colmap_preview": colmap_preview} if colmap_preview else {}),
        )
        if count > best_count:
            best_model, best_count = model, count
            initialization = {"initialization": "forward_motion", "initial_pair": list(seed[1])}
        if best_count >= min(3, frame_count):
            break

    def standard_map():
        progress(Message("Восстановление движения камеры и геометрии шота стандартным методом."))
        return _map_sparse(tool, mapping, ["--Mapper.init_min_tri_angle", "8"], run_dir,
                           _registration_progress(progress, frame_count), cancel,
                           **preview_args)

    # The standard mapper rejects near-axial initial translations. When independent image matches
    # already confirmed forward parallax, give a different scale/lens the first recovery attempt.
    has_seed_frames = bool(seed_frames and len(seed_frames) >= 3)
    defer_standard = has_seed_frames and bool(seeds) and best_count < min(3, frame_count)
    if best_count < frame_count and not defer_standard:
        model, count = standard_map()
        if count > best_count:
            best_model, best_count, initialization = model, count, {}
    if has_seed_frames and best_count < max(3, math.ceil(0.8 * frame_count)):
        seed_directory = run_dir / "multiscale"
        seed_directory.mkdir()
        seed_list = seed_directory / "frames.txt"
        seed_list.write_text("\n".join(seed_frames) + "\n", encoding="utf-8")
        progress(Message("Строю разреженную опорную модель COLMAP для инициализации."))
        coarse = PREVIEW_LEVELS["draft"]
        # The extractor's default 1.2x-long-side focal guess is often too narrow for a forward-moving
        # wide-angle shot. Try a 71-degree field of view, then the original 45-degree starting lens.
        # Both remain free in bundle adjustment. A user-supplied focal stays locked throughout.
        for attempt, factor in enumerate((0.7, 1.2) if focal_px is None else (1.2,), 1):
            try:
                seed_model, seed_binary, seed_info = _solve_model(
                    tool, frames_dir, seed_list, seed_directory / f"coarse-{attempt}", size, seed_frames,
                    use_gpu=use_gpu, camera_model=camera_model, focal_px=focal_px, masks_dir=masks_dir,
                    feature_max_size=min(feature_max_size or coarse.sift_size, coarse.sift_size),
                    quality=coarse, initial_focal_factor=factor, progress=progress, cancel=cancel,
                    **({"tracking_overrides": tracking_overrides} if tracking_overrides else {}),
                    **({"colmap_preview": colmap_preview} if colmap_preview else {}),
                )
            except _InsufficientModel:
                continue
            if quality == coarse and names == seed_frames:
                model, count = seed_binary, _registered_count(seed_binary)
                fixed = count
            else:
                transfer = seed_directory / f"transfer-{attempt}"
                transfer.mkdir()
                model, count, fixed = _map_from_poses(
                    tool, database_path, matcher, frames_dir, seed_model, transfer,
                    names, threads, focal_px is None, progress, cancel,
                )
            if count > best_count:
                best_model, best_count = model, count
                initialization = {**seed_info, "initialization": "multiscale_colmap", "seed_frames": fixed}
            if best_count == frame_count:
                break
    if best_count < frame_count and defer_standard:
        model, count = standard_map()
        if count > best_count:
            best_model, best_count, initialization = model, count, {}
    if best_model is None or best_count < min(3, frame_count):
        raise _InsufficientModel(Message(
            "Не удалось подтвердить движение камеры. Зарегистрировано кадров: {0} из {1}. "
            "Для расчёта глубины нужны детали неподвижной сцены на разном расстоянии, видимые с разных позиций. "
            "Проверьте диапазон и маски движущихся объектов. Журнал — {2}", best_count, frame_count, run_dir / "mapper.log",
        ))

    text_model = run_dir / "model"
    text_model.mkdir()
    _run_colmap(
        tool, "model_converter",
        ["--input_path", str(best_model), "--output_path", str(text_model), "--output_type", "TXT"],
        run_dir, progress, cancel,
    )
    return text_model, best_model, initialization


def _map_forward(tool, database, matcher, mapping, directory, names, seed,
                 threads, refine_focal, progress, cancel, colmap_preview=None) -> tuple[Path | None, int]:
    directory.mkdir()
    (first, second), pair_names = seed
    keys = forward_keyframes(names, pair_names)
    key_list = directory / "keyframes.txt"
    key_list.write_text("".join(names[i] + "\n" for i in keys), encoding="utf-8")
    progress(Message("Продольное движение камеры · строю 3D-модель по {0} опорным кадрам.", len(keys)))
    model, count = _map_sparse(tool, mapping, [
        "--Mapper.image_list_path", str(key_list),
        "--Mapper.init_image_id1", str(first), "--Mapper.init_image_id2", str(second),
        "--Mapper.init_max_forward_motion", "1", "--Mapper.init_min_tri_angle", "2",
        "--Mapper.init_num_trials", "1", "--Mapper.multiple_models", "0",
        "--Mapper.ba_refine_extra_params", "0",
    ], directory, _registration_progress(progress, len(keys)), cancel,
        **({"colmap_preview": colmap_preview, "frame_count": len(keys)} if colmap_preview else {}))
    if model is None or count < 3:
        return None, 0

    if len(keys) < len(names):
        pairs = directory / "pairs.txt"
        write_registration_pairs(pairs, names, keys)
        progress(Message("Сопоставляю промежуточные кадры с опорными."))
        _run_colmap(tool, "matches_importer", [
            *database, *matcher, "--match_type", "pairs", "--match_list_path", str(pairs),
        ], directory, progress, cancel)
        model = _register_images(tool, database, model, directory, threads,
                                 _registration_progress(progress, len(names)), cancel)

    # Lens distortion and forward translation are weakly constrained by just
    # two views. Refine the requested lens only after fitting the trajectory.
    adjusted = _adjust_model(tool, model, directory, refine_focal, progress, cancel)
    return adjusted, _registered_count(adjusted)


def _register_images(tool, database, model, directory, threads, progress, cancel):
    registered = directory / "registered"
    registered.mkdir()
    progress(Message("Рассчитываю позу каждого кадра по точкам опорной 3D-модели."))
    _run_colmap(tool, "image_registrator", [
        *database, "--input_path", str(model), "--output_path", str(registered),
        "--Mapper.num_threads", threads, "--Mapper.structure_less_registration_fallback", "0",
        "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0",
    ], directory, progress, cancel)
    return registered


def _adjust_model(tool, model, directory, refine_focal, progress, cancel):
    adjusted = directory / "adjusted"
    adjusted.mkdir()
    progress(Message("Совместно уточняю оптику, позы и 3D-точки по всему шоту."))
    _run_colmap(tool, "bundle_adjuster", [
        "--input_path", str(model), "--output_path", str(adjusted),
        "--BundleAdjustment.refine_focal_length", "1" if refine_focal else "0",
    ], directory, progress, cancel)
    return adjusted


def _map_from_poses(tool, database_path, matcher, frames_dir, seed_model, directory,
                    names, threads, refine_focal, progress, cancel):
    # Seed and target extraction can assign different image IDs and completely different features.
    # Transfer only camera extrinsics/intrinsics, then triangulate the target database's observations.
    poses = directory / "poses"
    matched = write_seed_poses(seed_model, poses, database_path)
    keys = [i for i, name in enumerate(names) if name in matched]
    if len(keys) < 3:
        return None, 0, len(keys)
    seed_list = directory / "registered_seed.txt"
    seed_list.write_text("".join(names[i] + "\n" for i in keys), encoding="utf-8")
    pairs = directory / "pairs.txt"
    write_registration_pairs(pairs, names, keys, match_keyframes=True)
    database = ["--database_path", str(database_path)]
    progress(Message("Сопоставляю промежуточные кадры с опорными."))
    _run_colmap(tool, "matches_importer", [
        *database, *matcher, "--match_type", "pairs", "--match_list_path", str(pairs),
    ], directory, progress, cancel)

    progress(Message("Триангулирую SIFT-точки выбранной детализации."))
    triangulator = [*database, "--image_path", str(frames_dir), "--Mapper.num_threads", threads]
    landmarks = directory / "landmarks"
    landmarks.mkdir()
    _run_colmap(tool, "point_triangulator", [
        *triangulator, "--input_path", str(poses), "--output_path", str(landmarks),
        "--clear_points", "1", "--Mapper.image_list_path", str(seed_list),
    ], landmarks, progress, cancel)
    if _record_count(landmarks / "points3D.bin") < 30:
        return None, 0, len(keys)
    registered = _register_images(tool, database, landmarks, directory, threads,
                                  _registration_progress(progress, len(names)), cancel)
    # image_registrator localizes against the seed but does not add new structure.
    # Triangulate all registered frames before jointly adjusting the measured poses and high-detail landmarks.
    complete = directory / "complete"
    complete.mkdir()
    _run_colmap(tool, "point_triangulator", [
        *triangulator, "--input_path", str(registered), "--output_path", str(complete), "--clear_points", "0",
    ], complete, progress, cancel)
    adjusted = _adjust_model(tool, complete, directory, refine_focal, progress, cancel)
    return adjusted, _registered_count(adjusted), len(keys)


def _registered_count(directory: Path) -> int:
    return _record_count(directory / "images.bin")


def _record_count(file: Path) -> int:
    if not file.is_file():
        return 0
    with file.open("rb") as binary:
        header = binary.read(8)
    return struct.unpack("<Q", header)[0] if len(header) == 8 else 0


def _map_sparse(tool, mapping, initialization, run_dir, progress, cancel, colmap_preview=None,
                frame_count=None) -> tuple[Path | None, int]:
    sparse = run_dir / "sparse"
    sparse.mkdir()
    with (TemporaryDirectory(prefix=".live-", dir=run_dir) if colmap_preview else nullcontext(None)) as snapshots:
        args = [*mapping, "--output_path", str(sparse), *initialization]
        try:
            if snapshots:
                directory = Path(snapshots)
                extra = ["--Mapper.snapshot_path", str(directory),
                         "--Mapper.snapshot_frames_freq", str(max(4, frame_count // 7))]
                try:
                    _run_colmap(tool, "mapper", [*args, *extra], run_dir, progress, cancel,
                                observe=lambda: colmap_preview.snapshot(directory))
                except _CommandError as exc:
                    if "snapshot_frames_freq" not in exc.tail:
                        raise
                    _run_colmap(tool, "mapper", args, run_dir, progress, cancel)
            else:
                _run_colmap(tool, "mapper", args, run_dir, progress, cancel)
        except _CommandError as exc:
            if "Failed to create any sparse model" not in exc.tail:
                raise

    best_model = None
    best_count = 0
    for directory in sorted(sparse.iterdir()):
        count = _registered_count(directory)
        if count > best_count:
            best_model, best_count = directory, count
    return best_model, best_count


def _model_lines(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                yield stripped.split()


def _rotation_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


def _projection_calibration(camera: dict) -> tuple[np.ndarray, np.ndarray]:
    params = camera["params"]
    if camera["model"] in _SINGLE_FOCAL:
        fx, cx, cy, *radial = params
        fy = fx
        distortion = [*radial, *([0.0] * (4 - len(radial)))]
    else:
        fx, fy, cx, cy, *distortion = params
        if not distortion:
            distortion = [0.0] * 4
    # Keep the unshifted principal point so residuals use the convention of
    # the observations in images.txt.
    intrinsic = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return intrinsic, np.asarray(distortion, dtype=np.float64)


def project_points(camera: dict, world_from_camera: list, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return projections in COLMAP pixel coordinates, plus positive-depth visibility."""
    pose = np.asarray(world_from_camera, dtype=np.float64)
    in_camera = (points - pose[:3, 3]) @ pose[:3, :3]
    intrinsic, distortion = _projection_calibration(camera)
    projected, _ = cv2.projectPoints(in_camera, np.zeros(3), np.zeros(3), intrinsic, distortion)
    xy = projected.reshape(-1, 2)
    return xy, (in_camera[:, 2] > 1e-6) & np.isfinite(xy).all(axis=1)


def _quality(errors: np.ndarray) -> tuple[float | None, float | None]:
    if not errors.size:
        return None, None
    return float(np.median(errors)), float(np.percentile(errors, 95))


def _load_model(
    model: Path,
    binary: Path,
    size: tuple[int, int],
    frames: list[dict],
    backend: str,
    cancel: Event | None,
    live=None,
) -> dict:
    cameras = {
        camera_id: {"model": name, "width": int(width), "height": int(height), "params": [float(p) for p in params]}
        for camera_id, name, width, height, *params in _model_lines(model / "cameras.txt")
    }
    calibrations = {camera_id: _projection_calibration(camera) for camera_id, camera in cameras.items()}
    points = {}
    for index, row in enumerate(_model_lines(model / "points3D.txt")):
        if index % 512 == 0:
            _check_cancel(cancel)
        point_id = int(row[0])
        xyz = [float(value) for value in row[1:4]]
        error = float(row[7])
        if math.isfinite(error) and all(math.isfinite(value) for value in xyz):
            points[point_id] = {
                "id": point_id,
                "xyz": xyz,
                "rgb": [int(value) for value in row[4:7]],
                "error_px": error,
                "track_length": (len(row) - 8) // 2,
            }

    result_frames = [
        dict(frame, camera_id=None, world_from_camera=None, observations=[], observation_count=0,
             median_error_px=None, p95_error_px=None)
        for frame in frames
    ]
    result_by_name = {frame["file_name"]: frame for frame in result_frames}
    all_errors = []
    next_preview = 0.
    with (model / "images.txt").open(encoding="utf-8") as images:
        for line in images:
            _check_cancel(cancel)
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            _, qw, qx, qy, qz, tx, ty, tz, camera_id, name = line.strip().split(maxsplit=9)
            # An image with no observations still owns an empty second line.
            measurements = next(images, "").split()
            frame = result_by_name.get(name)
            if frame is None:
                continue
            rotation = _rotation_matrix(np.array([qw, qx, qy, qz], dtype=np.float64))
            translation = np.array([tx, ty, tz], dtype=np.float64)
            world_from_camera = np.eye(4)
            world_from_camera[:3, :3] = rotation.T
            world_from_camera[:3, 3] = -(rotation.T @ translation)
            if not np.isfinite(world_from_camera).all():
                continue
            frame["camera_id"] = camera_id
            frame["world_from_camera"] = world_from_camera.tolist()

            visible = []
            for x, y, point in zip(measurements[0::3], measurements[1::3], measurements[2::3]):
                point_id = int(point)
                if point_id in points:
                    visible.append((point_id, float(x), float(y)))
            if not visible:
                continue
            xyz = np.asarray([points[point_id]["xyz"] for point_id, _, _ in visible], dtype=np.float64)
            uv = np.asarray([(x, y) for _, x, y in visible], dtype=np.float64)
            intrinsic, distortion = calibrations[camera_id]
            projected, _ = cv2.projectPoints(xyz, cv2.Rodrigues(rotation)[0], translation, intrinsic, distortion)
            errors = np.linalg.norm(projected.reshape(-1, 2) - uv, axis=1)
            finite = np.isfinite(errors)
            observations = [
                [point_id, x, y, float(error)]
                for (point_id, x, y), error, valid in zip(visible, errors, finite)
                if valid
            ]
            frame["observations"] = observations
            frame["observation_count"] = len(observations)
            errors = errors[finite]
            all_errors.append(errors)
            frame["median_error_px"], frame["p95_error_px"] = _quality(errors)
            if live and time.monotonic() >= next_preview:
                live(frame_preview(frame, Message("Камера · проверка репроекции")))
                next_preview = time.monotonic() + .28

    median, p95 = _quality(np.concatenate(all_errors) if all_errors else np.empty(0))
    registered = sum(frame["world_from_camera"] is not None for frame in result_frames)
    if registered < 2:
        raise RuntimeError(Message("В модели COLMAP найдено меньше двух поз исходных кадров."))
    return {
        "image_size": list(size),
        "cameras": cameras,
        "frames": result_frames,
        "points": list(points.values()),
        "summary": {
            "registered_frames": registered,
            "total_frames": len(result_frames),
            "point_count": len(points),
            "median_error_px": median,
            "p95_error_px": p95,
            "backend": backend,
        },
        "colmap_model_dir": str(model),
        "colmap_binary_dir": str(binary),
    }


def _recover_camera_model(
    tool, *, database, model, frames_dir, names, work_dir, masks_dir, use_gpu, tracking_overrides, progress, cancel,
):
    threads = str(min(os.cpu_count() or 4, 8))
    options = tracking_overrides or TrackingOverrides()

    def run(stage, args, folder):
        _run_colmap(tool, stage, args, folder, progress, cancel)

    def match(database_args, pairs, folder):
        args = [*database_args, "--match_type", "pairs", "--match_list_path", str(pairs),
                "--FeatureMatching.num_threads", threads, "--FeatureMatching.guided_matching", "1"]
        if options.max_matches:
            args += ["--FeatureMatching.max_num_matches", str(options.max_matches)]
        if options.sift_match_ratio:
            args += ["--SiftMatching.max_ratio", str(options.sift_match_ratio)]
        if use_gpu:
            try:
                run("matches_importer", [*args, "--FeatureMatching.use_gpu", "1"], folder)
                return
            except _CommandError:
                progress(Message("Сопоставление при восстановлении поз продолжается на CPU."))
        run("matches_importer", [*args, "--FeatureMatching.use_gpu", "0"], folder)

    return recover_native_model(database=database, model=model, frames_dir=frames_dir, names=names,
                                work_dir=work_dir, masks_dir=masks_dir, threads=threads, run=run, match=match,
                                read_image=_read_image, progress=progress, cancel=cancel)


def recover_camera_model(
    *, colmap: Path, database: Path, model: Path, frames_dir: Path, names: list[str], work_dir: Path,
    masks_dir: Path | None = None, use_gpu: bool = True, tracking_overrides: TrackingOverrides | None = None,
    progress: Progress | None = None, cancel: Event | None = None,
) -> CameraModelRecovery:
    """Recover a saved model's missing poses without changing its database or files."""
    _check_cancel(cancel)
    return _recover_camera_model(
        _colmap_executable(Path(colmap)), database=Path(database).resolve(), model=Path(model).resolve(),
        frames_dir=Path(frames_dir).resolve(), names=names, work_dir=Path(work_dir).resolve(),
        masks_dir=Path(masks_dir).resolve() if masks_dir is not None else None, use_gpu=use_gpu,
        tracking_overrides=tracking_overrides, progress=progress or (lambda _message: None), cancel=cancel,
    )


def _mark_recovery(solution, recovery):
    if recovery.recovered_names:
        for frame in solution["frames"]:
            if frame["file_name"] in recovery.recovered_names and frame["world_from_camera"] is not None:
                frame["pose_source"] = "colmap_recovered"
    solution["pose_recovery"] = {
        **recovery.summary,
        "original_names": sorted(recovery.original_names),
        "recovered_names": sorted(recovery.recovered_names),
    }
    solution["summary"]["recovered_frames"] = len(recovery.recovered_names)
    if recovery.database.is_file():
        solution["colmap_feature_database"] = str(recovery.database)
    return solution


def _load_recovered_camera(recovery, *, tool, size, frames, backend, work_dir, progress, cancel, live):
    work_dir.mkdir(parents=True, exist_ok=True)
    text = Path(mkdtemp(prefix="recovered-text-", dir=work_dir))
    _run_colmap(tool, "model_converter", [
        "--input_path", str(recovery.model), "--output_path", str(text), "--output_type", "TXT",
    ], text, progress, cancel)
    solution = _load_model(text, recovery.model, size, frames, backend, cancel, live=live)
    measured = {frame["file_name"] for frame in solution["frames"] if frame["world_from_camera"] is not None}
    if (recovery.original_names | recovery.recovered_names) - measured:
        raise ValueError(Message("В итоговой модели отсутствуют проверенные позы камеры."))
    return _mark_recovery(solution, recovery)


def load_recovered_camera(
    recovery: CameraModelRecovery, *, colmap: Path, size: tuple[int, int], frames: list[dict], backend: str,
    work_dir: Path, progress: Progress | None = None, cancel: Event | None = None, live=None,
) -> dict:
    """Load a verified binary recovery using the app's normal camera model reader."""
    _check_cancel(cancel)
    return _load_recovered_camera(recovery, tool=_colmap_executable(Path(colmap)), size=size, frames=frames,
                                  backend=backend, work_dir=Path(work_dir).resolve(),
                                  progress=progress or (lambda _message: None), cancel=cancel, live=live)


def solve_shot(
    frames_dir: Path,
    work_dir: Path,
    frames: list[dict],
    *,
    colmap: Path,
    use_gpu: bool = True,
    camera_model: str = "SIMPLE_RADIAL",
    focal_px: float | None = None,
    masks_dir: Path | None = None,
    ignored_tracks: set[int] | None = None,
    previous: dict | None = None,
    excluded_observations: dict[str, list[list[float]]] | None = None,
    feature_max_size: int | None = 1920,
    preview: bool = False,
    preview_quality: str = DEFAULT_QUALITY,
    tracking_overrides: TrackingOverrides | None = None,
    progress: Progress | None = None,
    cancel: Event | None = None,
    live=None,
) -> dict:
    """Return poses for one continuous shot and preserve its COLMAP models."""
    started = time.monotonic()
    notify = progress or (lambda _message: None)
    _check_cancel(cancel)
    if len(frames) < 2:
        raise RuntimeError(Message("Для расчёта камеры нужно минимум два кадра."))
    first_plate_index = frames[0].get("plate_index")
    if first_plate_index is not None:
        if (type(first_plate_index) is not int or first_plate_index < 0
                or any(frame.get("plate_index") != first_plate_index + local or frame.get("index") != local
                       for local, frame in enumerate(frames))):
            raise ValueError(Message("Кадры диапазона должны идти подряд в порядке исходного таймлайна."))
    if camera_model not in CAMERA_MODELS:
        raise RuntimeError(Message("Модель объектива не поддерживается — {0}", camera_model))
    if focal_px is not None and (not math.isfinite(focal_px) or focal_px <= 0):
        raise RuntimeError(Message("Фокусное расстояние в пикселях должно быть положительным."))
    if feature_max_size is not None and feature_max_size < 1:
        raise RuntimeError(Message("Лимит размера кадра для SIFT должен быть положительным."))

    frames_dir = Path(frames_dir).resolve()
    masks_dir = Path(masks_dir).resolve() if masks_dir is not None else None
    names = [frame["file_name"] for frame in frames]
    if len(set(names)) != len(names) or any(not name or Path(name).name != name or "\n" in name or "\r" in name for name in names):
        raise RuntimeError(Message("Имена кадров должны быть уникальными именами файлов."))

    height, width = _read_image(frames_dir / names[0], cv2.IMREAD_GRAYSCALE).shape
    size = (width, height)
    tool = _colmap_executable(Path(colmap))
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="preview-" if preview else "solve-", dir=work_dir))
    quality = PREVIEW_LEVELS[preview_quality] if preview else None
    keys = preview_keyframes(frames, quality) if preview else list(range(len(frames)))
    model_names = [names[i] for i in keys]
    if preview:
        feature_max_size = min(feature_max_size or quality.sift_size, quality.sift_size)
        notify(Message("Быстрое превью · опорных кадров {0} из {1}.", len(keys), len(frames)))
    names_path = run_dir / "frames.txt"
    names_path.write_text("\n".join(model_names) + "\n", encoding="utf-8")
    masks = _prepare_masks(
        frames, run_dir, size, masks_dir, ignored_tracks, previous, cancel, excluded_observations,
    )

    settings = dict(
        camera_model=camera_model, focal_px=focal_px, masks_dir=masks,
        feature_max_size=feature_max_size, quality=quality, progress=notify, cancel=cancel,
    )
    settings["seed_frames"] = seed_frame_names(frames, keys)
    overrides = tracking_overrides or TrackingOverrides()
    custom_tracking = overrides.record()
    if custom_tracking:
        settings["tracking_overrides"] = overrides
    if live:
        settings["colmap_preview"] = ColmapPreview(frames, live)
    backend = "gpu" if use_gpu else "cpu"
    try:
        model, binary, initialization = _solve_model(
            tool, frames_dir, names_path, run_dir / backend, size, model_names, use_gpu=use_gpu, **settings,
        )
    except _CommandError as exc:
        if not use_gpu or exc.stage not in {"feature_extractor", "sequential_matcher", "matches_importer"}:
            raise
        notify(Message("Обработка на GPU прервалась. Повторяю расчёт на CPU."))
        backend = "cpu"
        model, binary, initialization = _solve_model(
            tool, frames_dir, names_path, run_dir / backend, size, model_names, use_gpu=False, **settings,
        )
    database = run_dir / backend / "features.db"
    recovery = None
    if not preview and _registered_count(binary) < len(frames):
        recovery = _recover_camera_model(
            tool, database=database, model=binary, frames_dir=frames_dir, names=names, work_dir=run_dir,
            masks_dir=masks, use_gpu=backend == "gpu", tracking_overrides=tracking_overrides,
            progress=notify, cancel=cancel,
        )
    notify(Message("Измерение ошибки репроекции в пикселях исходного кадра."))
    solution = None
    if recovery and recovery.recovered_names:
        try:
            solution = _load_recovered_camera(
                recovery, tool=tool, size=size, frames=frames, backend=backend, work_dir=run_dir,
                progress=notify, cancel=cancel, live=live,
            )
        except InterruptedError:
            raise
        except (OSError, RuntimeError, ValueError, KeyError, cv2.error) as error:
            notify(Message("Сохранено исходное решение камеры · {0}", str(error)))
            recovery = None
    if solution is None:
        solution = _load_model(model, binary, size, frames, backend, cancel, **({"live": live} if live else {}))
        if recovery is not None:
            _mark_recovery(solution, recovery)
        elif database.is_file():
            solution["colmap_feature_database"] = str(database)
    if preview:
        calibrations = {key: _projection_calibration(camera) for key, camera in solution["cameras"].items()}
        solution = track_intermediate_frames(solution, keys, frames_dir, masks, calibrations, notify, cancel, quality,
                                             **({"live": live} if live else {}))
        solution["summary"].update(preview_quality=preview_quality, keyframes_per_second=quality.keyframes_per_second,
                                   feature_limit=overrides.max_features or quality.features, flow_max_size=quality.flow_size)
    elif recovery and recovery.recovered_names:
        from .camera_stabilize import stabilize_recovered_camera

        solution = stabilize_recovered_camera(solution, frames_dir, masks, progress=notify, cancel=cancel)
    if custom_tracking:
        solution["summary"]["tracking_overrides"] = custom_tracking
    solution["summary"].update(initialization)
    if first_plate_index is not None:
        solution["tracking_range"] = [first_plate_index, first_plate_index + len(frames) - 1]
    if masks is not None:
        solution["effective_masks_dir"] = str(masks)
    _check_cancel(cancel)
    solution["summary"].update(profile="preview" if preview else "full", elapsed_seconds=time.monotonic() - started)
    return solution
