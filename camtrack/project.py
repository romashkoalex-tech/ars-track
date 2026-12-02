from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
import json
import math
from pathlib import Path, PureWindowsPath
import re
import statistics
import subprocess
import tempfile
from threading import Event
from typing import Callable

import cv2
import numpy as np

from .i18n import Message
from .preview_media import PROXY_EDGE, proxy_path


Progress = Callable[[str], None]
MANIFEST = "project.json"
SOLUTION = "solution.json"
PROJECT_FOLDERS = {name: name for name in ("frames", "masks", "work", "splats", "exports")}
STANDARD_RATES = tuple(map(Fraction, (
    "24000/1001", "24", "25", "30000/1001", "30", "48000/1001",
    "48", "50", "60000/1001", "60", "100", "120000/1001", "120", "240",
)))


def report(progress: Progress | None, message: str) -> None:
    if progress:
        progress(message)


def check_cancel(cancel: Event | None) -> None:
    if cancel and cancel.is_set():
        raise InterruptedError(Message("Операция отменена."))


def write_json(path: Path, data: dict, *, pretty: bool = False) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False,
                      indent=2 if pretty else None, separators=None if pretty else (",", ":"))
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def project_asset_path(directory: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute() or PureWindowsPath(value).drive:
        return path
    return directory / str(value).replace("\\", "/")


def capture(command: list[str], cancel: Event | None = None, *, observe=None) -> str:
    check_cancel(cancel)
    with subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            while True:
                check_cancel(cancel)
                if observe is not None:
                    observe()
                try:
                    stdout, stderr = process.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            process.kill()
            process.communicate()
            raise
    if process.returncode:
        lines = stderr.decode("utf-8", errors="replace").strip().splitlines()
        details = "\n".join(lines[-12:]) if lines else Message("код {0}", process.returncode)
        raise RuntimeError(Message("Ошибка {0}. {1}", Path(command[0]).name, details))
    return stdout.decode("utf-8", errors="replace")


def _parse_rate(value: str | None) -> Fraction | None:
    try:
        rate = Fraction(value or "0")
    except (ValueError, ZeroDivisionError):
        return None
    return rate if 0 < rate <= 1000 else None


def _time(value: str | float | None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _video_timing(probe: dict, requested_fps: str | None) -> tuple[Fraction, list, bool]:
    stream = probe["streams"][0]
    timestamps = [_time(frame.get("best_effort_timestamp_time")) for frame in probe.get("frames", [])]
    valid_times = [value for value in timestamps if value is not None]
    deltas = [after - before for before, after in zip(valid_times, valid_times[1:])]
    positive_deltas = [delta for delta in deltas if delta > 0]
    average = _parse_rate(stream.get("avg_frame_rate"))
    nominal = _parse_rate(stream.get("r_frame_rate"))
    requested = _parse_rate(requested_fps)
    if requested_fps and requested is None:
        raise ValueError(Message("Частота кадров должна быть положительным числом или дробью."))
    typical = 1 / statistics.median(positive_deltas) if positive_deltas else None
    natural = nominal or average
    if typical and (natural is None or abs(float(natural) / typical - 1) > 0.015):
        nearest = min(STANDARD_RATES, key=lambda rate: abs(float(rate) - typical))
        if abs(float(nearest) / typical - 1) <= 0.015:
            natural = nearest
        else:
            natural = average or Fraction(typical).limit_denominator(1001)
    rate = requested or natural
    if not rate:
        raise RuntimeError(Message("Не удалось определить FPS. Задайте частоту кадров при импорте."))
    timebase = _parse_rate(stream.get("time_base"))
    tolerance = max(0.000002, float(timebase or 0) * 1.05, 0.001 / float(rate))
    irregular = any(abs(delta - float(1 / rate)) > tolerance for delta in deltas)
    if len(valid_times) != len(timestamps) or not timestamps:
        irregular = True
    return rate, timestamps, irregular or (requested is not None and requested != natural)


def _source_frame_map(timestamps: list, count: int, rate: Fraction, resampled: bool) -> list[int | None]:
    if not resampled and count == len(timestamps):
        return list(range(count))
    known = [(index, time) for index, time in enumerate(timestamps) if time is not None]
    if not known:
        return [None] * count
    start = known[0][1]
    positions = [math.floor((time - start) * float(rate) + 0.500001) for _, time in known]
    if positions != sorted(positions):
        return [None] * count
    return [known[max(0, bisect_right(positions, index) - 1)][0] for index in range(count)]


def _slug(name: str) -> str:
    value = re.sub(r"[^\w-]+", "-", name, flags=re.UNICODE).strip("-_")
    return value[:48] or "shot"


def project_folder_name(title: str) -> str:
    name = _slug(title)
    return "shot-" + name if PureWindowsPath(name).is_reserved() else name


def validate_folders(folders: dict | None) -> dict:
    if folders is not None and not isinstance(folders, dict):
        raise ValueError(Message("Некорректная структура папок проекта."))
    result = {}
    occupied = set()
    for key, default in PROJECT_FOLDERS.items():
        value = (folders or {}).get(key, default)
        value = value.strip().replace("\\", "/") if isinstance(value, str) else ""
        parts = value.split("/")
        if any(not part or part in (".", "..") or part.endswith((" ", "."))
               or re.search(r'[<>:"|?*\x00-\x1f]', part) or PureWindowsPath(part).is_reserved() for part in parts):
            raise ValueError(Message("Папка «{0}» должна быть относительным путём внутри проекта.", value))
        lower = value.casefold()
        if (parts[0].casefold() in (MANIFEST, SOLUTION, "solution.preview.json")
                or any(lower == old or lower.startswith(old + "/") or old.startswith(lower + "/") for old in occupied)):
            raise ValueError(Message("Для кадров, масок, расчётов, сплатов и экспорта нужны отдельные папки."))
        result[key] = value
        occupied.add(lower)
    return result


def create_project(parent: Path, title: str, folders: dict | None = None) -> ShotProject:
    title = title.strip()
    if not title:
        raise ValueError(Message("Введите название проекта."))
    layout = validate_folders(folders)
    parent = parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / project_folder_name(title)
    if target.exists():
        raise FileExistsError(Message("Папка проекта уже существует · {0}", target))
    data = dict(version=1, title=title, frames=[], fps="24/1", image_size=[1, 1], folders=layout)
    with tempfile.TemporaryDirectory(prefix=".project-", dir=parent) as temp:
        staging = Path(temp) / "project"
        for folder in layout.values():
            (staging / folder).mkdir(parents=True, exist_ok=True)
        write_json(staging / MANIFEST, data)
        staging.rename(target)
    return ShotProject(target, data)


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(Message("Не удалось открыть изображение {0}.", path.name))
    return image


def with_observation_stats(solution: dict, frames: list[dict]) -> dict:
    point_errors = defaultdict(list)
    for frame in frames:
        for point_id, _, _, error in frame.get("observations", ()):
            point_errors[int(point_id)].append(error)
    points = [
        dict(point, error_px=float(np.mean(point_errors[point["id"]])), track_length=len(point_errors[point["id"]]))
        if point["id"] in point_errors else point
        for point in solution.get("points", ())
    ]
    summary = dict(solution.get("summary", {}))
    residuals = np.fromiter((e for values in point_errors.values() for e in values), dtype=float)
    if residuals.size:
        median, p95 = np.percentile(residuals, [50, 95])
        summary.update(median_error_px=float(median), p95_error_px=float(p95))
    return dict(solution, frames=frames, points=points, summary=summary)


@dataclass
class ShotProject:
    directory: Path
    data: dict

    @classmethod
    def open(cls, path: Path) -> ShotProject:
        manifest = (path / MANIFEST if path.is_dir() else path).resolve()
        with manifest.open(encoding="utf-8") as stream:
            data = json.load(stream)
        if data.get("version") != 1 or not isinstance(data.get("frames"), list) or not _parse_rate(data.get("fps")):
            raise ValueError(Message("Файл проекта имеет неизвестный или повреждённый формат."))
        if "folders" in data:
            data["folders"] = validate_folders(data["folders"])
            for name in data["folders"].values():
                if not (manifest.parent / name).resolve().is_relative_to(manifest.parent):
                    raise ValueError(Message("Папка «{0}» должна быть относительным путём внутри проекта.", name))
        if any(frame.get("index") != index or Path(frame.get("file_name", "")).name != frame.get("file_name")
               or not frame.get("file_name")
               for index, frame in enumerate(data["frames"])):
            raise ValueError(Message("Список кадров проекта повреждён."))
        project = cls(manifest.parent, data)
        if "tracking_range" in data:
            project._checked_range(data["tracking_range"])
        if project.frames and not project.frame_path(0).is_file():
            raise FileNotFoundError(Message("В проекте отсутствует папка с декодированными кадрами."))
        return project

    @property
    def frames(self) -> list[dict]:
        return self.data["frames"]

    def _checked_range(self, bounds) -> tuple[int, int]:
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or any(type(value) is not int for value in bounds)):
            raise ValueError(Message("Границы диапазона должны быть целыми номерами кадров."))
        first, last = bounds
        if not 0 <= first < last < len(self.frames):
            raise ValueError(Message("Выберите минимум два кадра внутри шота из {0} кадров.", len(self.frames)))
        return first, last

    @property
    def tracking_range(self) -> tuple[int, int]:
        """Inclusive, zero-based positions on the full decoded plate timeline."""
        if not self.frames:
            return 0, -1
        return self._checked_range(self.data.get("tracking_range", (0, len(self.frames) - 1)))

    def set_tracking_range(self, first: int, last: int) -> None:
        """Persist the next solve range without invalidating the last completed solve."""
        bounds = self._checked_range((first, last))
        if bounds != self.tracking_range:
            value = list(bounds)
            write_json(self.directory / MANIFEST, {**self.data, "tracking_range": value})
            self.data["tracking_range"] = value

    def _frames_in_range(self, first: int, last: int) -> list[dict]:
        rate = Fraction(self.fps)
        return [
            dict(frame, plate_index=frame["index"], plate_time_seconds=frame["time_seconds"],
                 index=local, time_seconds=float(local / rate))
            for local, frame in enumerate(self.frames[first:last + 1])
        ]

    def tracking_frames(self) -> list[dict]:
        """Solve-local timing plus full-plate and original video frame references."""
        return self._frames_in_range(*self.tracking_range)

    @property
    def frames_dir(self) -> Path:
        return self.subdir("frames")

    @property
    def masks_dir(self) -> Path:
        return self.subdir("masks")

    def subdir(self, kind: str) -> Path:
        return self.directory / (self.data.get("folders") or {}).get(kind, PROJECT_FOLDERS[kind])

    @property
    def image_size(self) -> tuple[int, int]:
        width, height = self.data["image_size"]
        return width, height

    @property
    def fps(self) -> str:
        return self.data["fps"]

    def frame_path(self, index: int) -> Path:
        return self.frames_dir / self.frames[index]["file_name"]

    def mask_path(self, index: int) -> Path:
        return self.masks_dir / (self.frames[index]["file_name"] + ".png")

    def load_mask(self, index: int) -> np.ndarray:
        path = self.mask_path(index)
        width, height = self.image_size
        if not path.is_file():
            return np.full((height, width), 255, dtype=np.uint8)
        mask = read_gray(path)
        if mask.shape != (height, width):
            raise ValueError(Message("Размер маски {0} не совпадает с кадром.", path.name))
        return mask

    def save_mask(self, index: int, mask: np.ndarray) -> None:
        payload = None
        if not np.all(mask == 255):
            success, encoded = cv2.imencode(".png", mask)
            if not success:
                raise RuntimeError(Message("OpenCV не смог сохранить маску."))
            payload = encoded.tobytes()
        self.save_mask_png(index, payload)

    def save_mask_png(self, index: int, payload: bytes | None) -> None:
        path = self.mask_path(index)
        if payload is None:
            path.unlink(missing_ok=True)
        else:
            self.masks_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
                temp = Path(stream.name)
                stream.write(payload)
            try:
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)

    def save(self, *, workspace: dict | None = None) -> None:
        manifest = self.data if workspace is None else {**self.data, "workspace": workspace}
        write_json(self.directory / MANIFEST, manifest)
        if workspace is not None:
            self.data["workspace"] = workspace

    def _model_paths(self, solution: dict, relative: bool) -> dict:
        result = solution.copy()
        for key in ("colmap_model_dir", "colmap_binary_dir", "colmap_feature_database", "effective_masks_dir"):
            if not result.get(key):
                continue
            path = Path(result[key])
            if relative and path.is_absolute() and path.is_relative_to(self.directory):
                result[key] = path.relative_to(self.directory).as_posix()
            elif not relative:
                result[key] = str(project_asset_path(self.directory, result[key]))
        return result

    def _solution_timeline(self, solution: dict) -> dict:
        # Version 1 projects used the full plate and didn't store range information.
        bounds = self._checked_range(solution.get("tracking_range", (0, len(self.frames) - 1)))
        expected = self._frames_in_range(*bounds)
        solved = solution["frames"]
        if len(solved) != len(expected):
            raise ValueError(Message("Количество кадров решения не совпадает с его диапазоном."))
        frames = []
        for pose, plate in zip(solved, expected, strict=True):
            if (pose.get("file_name") != plate["file_name"] or pose.get("index") != plate["index"]
                    or pose.get("plate_index", plate["plate_index"]) != plate["plate_index"]):
                raise ValueError(Message("Рассчитанная траектория принадлежит другой последовательности кадров."))
            frames.append({**pose, **plate})
        return {**solution, "frames": frames, "tracking_range": list(bounds)}

    def result_state(self, preview: bool = False) -> dict:
        return self.data.setdefault("preview", {}) if preview else self.data

    def set_scene_alignment(self, settings: dict | None, *, preview: bool = False) -> None:
        self._update_scene_settings({"scene_alignment": settings} if settings is not None else {},
                                    () if settings is not None else ("scene_alignment",), preview)

    def set_test_cubes(self, cubes, *, preview: bool = False) -> None:
        self._update_scene_settings({"test_cubes": [cube.record() for cube in cubes]}, ("anchors",), preview)

    def save_point_tracks(self, tracks) -> None:
        records = [track.record() for track in tracks]
        previous = self.data.get("point_track_seq", 0)
        previous = previous if type(previous) is int else 0
        high_water = max(previous, max((row["id"] for row in records), default=0))
        updated = {"point_tracks": records, "point_track_seq": high_water}
        write_json(self.directory / MANIFEST, {**self.data, **updated})
        self.data.update(updated)

    def _update_scene_settings(self, values: dict, removed: tuple, preview: bool) -> None:
        state = self.result_state(preview)
        updated = {**state, **values}
        for key in removed:
            updated.pop(key, None)
        manifest = {**self.data, "preview": updated} if preview else updated
        write_json(self.directory / MANIFEST, manifest)
        for key in removed:
            state.pop(key, None)
        state.update(values)

    def solution_path(self, preview: bool = False, *, before_splats: bool = False) -> Path:
        path = self.directory / ("solution.preview.json" if preview else SOLUTION)
        return path.with_suffix(".before-splats.json") if before_splats else path

    def load_solution(self, path: Path | None = None, *, preview: bool = False) -> dict | None:
        path = self.solution_path(preview) if path is None else path
        if not path.is_file():
            return None
        with path.open(encoding="utf-8") as stream:
            solution = json.load(stream)
        return self._model_paths(self._solution_timeline(solution), relative=False)

    def save_solution(self, solution: dict) -> None:
        timeline = self._solution_timeline(solution)
        preview = solution.get("summary", {}).get("profile") == "preview"
        write_json(self.solution_path(preview), self._model_paths(timeline, relative=True))

    def set_splats(self, result: dict | None, *, preview: bool = False) -> None:
        value = None
        if result:
            value = result.copy()
            for key in ("ply", "preview", "metadata", "log"):
                if value.get(key):
                    path = Path(value[key])
                    if path.is_absolute() and path.is_relative_to(self.directory):
                        value[key] = path.relative_to(self.directory).as_posix()
        self.result_state(preview)["splats"] = value
        self.save()

    def load_splat_path(self, *, preview: bool = False) -> Path | None:
        value = (self.result_state(preview).get("splats") or {}).get("ply")
        if value:
            path = project_asset_path(self.directory, value).resolve()
            if path.is_file():
                return path
        return None


def import_video(
    video: Path, projects: Path, *, ffmpeg: Path, ffprobe: Path, requested_fps: str | None = None,
    progress: Progress | None = None, cancel: Event | None = None, into: ShotProject | None = None,
) -> ShotProject:
    video = video.resolve(strict=True)
    if into and into.frames:
        raise ValueError(Message("В проекте уже есть видео. Создайте новый проект для другого шота."))
    projects = into.directory if into else projects.resolve()
    projects.mkdir(parents=True, exist_ok=True)
    report(progress, Message("Читаю параметры видео и временные метки кадров…"))
    probe = json.loads(capture([
        str(ffprobe), "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,time_base,sample_aspect_ratio:"
        "stream_tags=timecode:stream_side_data=rotation:frame=best_effort_timestamp_time",
        "-of", "json", str(video),
    ], cancel))
    if not probe.get("streams"):
        raise RuntimeError(Message("В файле нет видеопотока."))
    rate, timestamps, resampled = _video_timing(probe, requested_fps)
    fps = f"{rate.numerator}/{rate.denominator}"
    report(progress, Message("Декодирую кадры · {0:.3f} кадр/с…", float(rate)))
    with tempfile.TemporaryDirectory(prefix=".import-", dir=projects) as staging:
        directory = Path(staging)
        payload = directory / "payload"
        frames_dir = payload / (into.frames_dir.relative_to(into.directory) if into else "frames")
        frames_dir.mkdir(parents=True)
        filters: list[str] = []
        if resampled:
            filters += ["setpts=PTS-STARTPTS", f"fps=fps={fps}:start_time=0:round=near"]
        sar = probe["streams"][0].get("sample_aspect_ratio")
        if sar not in (None, "N/A", "0:1", "1:1"):
            filters += ["scale=trunc(iw*sar+0.5):ih:flags=lanczos", "setsar=1"]
        filter_args = ["-vf", ",".join(filters)] if filters else []
        stream = probe["streams"][0]
        proxy_dir = directory / "playback"
        proxy_args = []
        if max(stream.get("width", 0), stream.get("height", 0)) > PROXY_EDGE:
            proxy_dir.mkdir()
            limit = f"scale=w='min(iw,{PROXY_EDGE})':h='min(ih,{PROXY_EDGE})':force_original_aspect_ratio=decrease:flags=area"
            proxy_args = ["-map", "0:v:0", "-vf", ",".join([*filters, limit]), "-fps_mode", "passthrough",
                          "-threads", "2", "-q:v", "3", "-pix_fmt", "yuvj444p", "-start_number", "0",
                          str(proxy_dir / "%06d.jpg")]
        checked = reported = 0

        def observe_frames():
            nonlocal checked, reported
            while (frames_dir / f"{checked:06d}.png").is_file():
                checked += 1
            # The newest path may still be open for writing.
            completed = checked - 1
            if completed <= reported:
                return
            reported = completed
            if not resampled and completed <= len(timestamps):
                report(progress, Message("Декодировано кадров · {0} / {1}", completed, len(timestamps)))
            else:
                report(progress, Message("Декодировано кадров · {0}", completed))

        capture([
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(video),
            "-map", "0:v:0", *filter_args, "-fps_mode", "passthrough", "-threads", "4",
            "-pix_fmt", "rgb24", "-compression_level", "2", "-start_number", "0",
            str(frames_dir / "%06d.png"), *proxy_args,
        ], cancel, observe=observe_frames if progress else None)
        images = sorted(frames_dir.glob("*.png"))
        if len(images) < 2:
            raise RuntimeError(Message("Нужно видео хотя бы с двумя декодируемыми кадрами."))
        report(progress, Message("Декодировано кадров · {0} / {1}", len(images), len(images)))
        height, width = read_gray(images[0]).shape
        mapping = _source_frame_map(timestamps, len(images), rate, resampled)
        frames = [
            {"index": index, "file_name": image.name, "time_seconds": float(index / rate),
             "source_frame": source, "source_time_seconds": timestamps[source] if source is not None else None}
            for index, (image, source) in enumerate(zip(images, mapping, strict=True))
        ]
        data = {
            "version": 1, "title": video.stem, "source": str(video), "fps": fps,
            "source_timecode": stream.get("tags", {}).get("timecode"),
            "source_sample_aspect_ratio": sar, "resampled": resampled,
            "image_size": [width, height], "frames": frames, "tracking_range": [0, len(frames) - 1],
            "ignored_tracks": [], "test_cubes": [],
        }
        if into:
            target = into.directory
            data = {**into.data, **data, "title": into.data["title"]}
            # Re-read the manifest at publication in case this project was populated elsewhere.
            if ShotProject.open(target).frames:
                raise ValueError(Message("В проекте уже есть видео. Создайте новый проект для другого шота."))
            destination = into.frames_dir
            check_cancel(cancel)
            if destination.exists():
                destination.rmdir()
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                frames_dir.rename(destination)
                try:
                    write_json(target / MANIFEST, data)
                except BaseException:
                    destination.rename(frames_dir)
                    raise
            except BaseException:
                destination.mkdir(exist_ok=True)
                raise
        else:
            ShotProject(payload, data).save()
            check_cancel(cancel)
            stem = f"{project_folder_name(video.stem)}-{datetime.now():%Y%m%d-%H%M%S}"
            target = projects / stem
            sequence = 2
            while target.exists():
                target = projects / f"{stem}-{sequence}"
                sequence += 1
            payload.rename(target)
        project = ShotProject(target, data)
        proxies = sorted(proxy_dir.glob("*.jpg"))
        if len(proxies) == len(images) and all(a.stem == b.stem for a, b in zip(proxies, images, strict=True)):
            cache = project.subdir("work") / "playback-v1"
            try:
                cache.mkdir(parents=True, exist_ok=True)
                for index, proxy in enumerate(proxies):
                    proxy.replace(proxy_path(cache, project.frame_path(index)))
            except OSError:
                pass  # Cache files are regenerated on demand if publication is unavailable.
    report(progress, Message("Импортировано {0} кадров · {1} × {2}.", len(frames), width, height))
    return ShotProject(target, data)
