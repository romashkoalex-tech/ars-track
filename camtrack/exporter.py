"""Export a solved shot and a consistent, rectified plate for compositing."""

from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

from .after_effects import write_after_effects
from .cinema4d_host import installed_engines, save_native
from .i18n import Message
from .job_preview import JobFrame
from .local_tools import BUNDLED_BLENDER
from .scene_cubes import CUBE_FACES, CUBE_VERTICES
from .scene_geometry import export_cloud, write_cube_obj


@dataclass
class Lens:
    width: int
    height: int
    source: np.ndarray
    distortion: np.ndarray
    fisheye: bool
    render: np.ndarray

    @property
    def focal_px(self):
        return float(self.render[0, 0])

    @property
    def needs_remap(self):
        return self.fisheye or np.any(self.distortion) or not np.allclose(
            self.source, self.render, rtol=0, atol=1e-5
        )

    def undistort_points(self, pixels, projection=None):
        if self.fisheye:
            return cv2.fisheye.undistortPoints(
                pixels, self.source, self.distortion, P=projection
            )
        return cv2.undistortPointsIter(
            pixels, self.source, self.distortion, None, projection,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-8),
        )

    def undistort_map(self):
        if self.fisheye:
            camera = self.source
            return cv2.fisheye.initUndistortRectifyMap(
                camera, self.distortion, np.eye(3), self.render,
                (self.width, self.height), cv2.CV_32FC1,
            )
        return cv2.initUndistortRectifyMap(
            self.source, self.distortion, None, self.render,
            (self.width, self.height), cv2.CV_32FC1,
        )

    def redistort_map(self, cancel):
        x_map = np.empty((self.height, self.width), dtype=np.float32)
        y_map = np.empty_like(x_map)
        columns = np.arange(self.width, dtype=np.float32)
        for start in range(0, self.height, 64):
            _check_cancel(cancel)
            end = min(start + 64, self.height)
            x, y = np.meshgrid(columns, np.arange(start, end, dtype=np.float32))
            grid = np.stack((x, y), axis=-1).reshape(-1, 1, 2)
            mapped = self.undistort_points(grid, self.render).reshape(end - start, self.width, 2)
            x_map[start:end] = mapped[:, :, 0]
            y_map[start:end] = mapped[:, :, 1]
        if not np.isfinite(x_map).all() or not np.isfinite(y_map).all():
            raise RuntimeError(Message("Не удалось вычислить обратную карту дисторсии объектива."))
        return x_map, y_map

    def render_info(self):
        return {
            "model": "PINHOLE",
            "width": self.width,
            "height": self.height,
            "params": [self.focal_px, self.focal_px, self.width / 2, self.height / 2],
            "requires_rectification": bool(self.needs_remap),
        }


def _lens(camera):
    model = camera["model"]
    params = list(map(float, camera["params"]))
    width, height = int(camera["width"]), int(camera["height"])
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx, cx, cy, *radial = params
        fy = fx
        distortion = (radial + [0.0] * 4)[:4]
    elif model in ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"):
        fx, fy, cx, cy, *distortion = params
        distortion = distortion or [0.0] * 4
    else:
        raise RuntimeError(Message("Для экспорта пока не поддерживается модель объектива {0}.", model))
    if width < 2 or height < 2 or min(fx, fy) <= 0 or not np.isfinite(params).all():
        raise RuntimeError(Message("Параметры калибровки камеры повреждены."))

    # COLMAP pixel centers start at (0.5, 0.5). OpenCV remap uses (0, 0).
    source = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]], dtype=np.float64)
    lens = Lens(
        width, height, source, np.asarray(distortion, dtype=np.float64),
        model == "OPENCV_FISHEYE", np.eye(3, dtype=np.float64),
    )
    center_x, center_y = (width - 1) / 2, (height - 1) / 2
    horizontal = np.linspace(0, width - 1, min(width, 1024))
    vertical = np.linspace(0, height - 1, min(height, 1024))
    border = np.concatenate((
        np.column_stack((horizontal, np.zeros_like(horizontal))),
        np.column_stack((horizontal, np.full_like(horizontal, height - 1))),
        np.column_stack((np.zeros_like(vertical), vertical)),
        np.column_stack((np.full_like(vertical, width - 1), vertical)),
    ))
    rays = lens.undistort_points(border.reshape(-1, 1, 2)).reshape(-1, 2)
    extent_x, extent_y = np.max(np.abs(rays), axis=0)
    if not np.isfinite(rays).all() or min(extent_x, extent_y) <= 0:
        raise RuntimeError(Message("Границы кадра не проецируются с этой калибровкой."))

    # Use one centered, square-pixel pinhole camera and fit the plate into it.
    # This also avoids relying on camera shift support in the FBX reader.
    focal = min(fx, fy, center_x / extent_x, center_y / extent_y)
    if focal < min(fx, fy) * 0.02:
        raise RuntimeError(Message("Калибровка даёт слишком широкую проекцию для экспорта pinhole."))
    lens.render = np.array(
        [[focal, 0, center_x], [0, focal, center_y], [0, 0, 1]], dtype=np.float64
    )
    return lens


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError(Message("Экспорт отменён."))


def _dump_json(path, payload):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def _write_image(path, image, parameters=()):
    try:
        ok, data = cv2.imencode(path.suffix, image, list(parameters))
        if ok:
            data.tofile(path)
            return
    except cv2.error as error:
        raise RuntimeError(Message("Не удалось сохранить {0}. {1}", path.name, error)) from error
    raise RuntimeError(Message("Не удалось сохранить {0}.", path.name))


def _write_stmap(path, uv_map, width, height, cancel):
    x_map, y_map = uv_map
    channels = np.empty((height, width, 3), dtype=np.float32)
    channels[:, :, 2] = (x_map + 0.5) / width
    channels[:, :, 1] = 1.0 - (y_map + 0.5) / height
    channels[:, :, 0] = 0.0
    # The OpenCV wheel reads the EXR setting from the Windows process at startup.
    encoder = """
import sys
import cv2
import numpy as np

image = np.load(sys.argv[1], mmap_mode="r")
ok, data = cv2.imencode(".exr", image, [
    cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT,
    cv2.IMWRITE_EXR_COMPRESSION, cv2.IMWRITE_EXR_COMPRESSION_ZIP,
])
if not ok:
    raise RuntimeError("OpenCV did not encode the EXR.")
data.tofile(sys.argv[2])
"""
    staging = path.with_suffix(".npy")
    log = path.with_suffix(".log")
    np.save(staging, channels)
    try:
        _run_process(
            [sys.executable, "-c", encoder, str(staging), str(path)], log, cancel,
            label=Message("Запись OpenEXR"), env=dict(os.environ, OPENCV_IO_ENABLE_OPENEXR="1"),
        )
    finally:
        staging.unlink(missing_ok=True)
        log.unlink(missing_ok=True)


def _write_media(stage, frames_dir, frames, lenses, *, plates, stmaps, progress, cancel, plate_prefix="", live=None):
    artifacts = {}
    if plates:
        (stage / "undistorted").mkdir()
        artifacts["undistorted"] = "undistorted"
    if stmaps:
        (stage / "stmaps").mkdir()
        artifacts["stmaps"] = "stmaps"

    paths_by_camera = {}
    lens_cache = None
    maps = None
    multiple_cameras = len(lenses) > 1
    next_preview = 0.
    for frame_number, frame in enumerate(frames, 1):
        _check_cancel(cancel)
        camera_id = frame["render_camera_id"]
        if camera_id is None:
            continue
        lens = lenses[camera_id]
        new_stmaps = stmaps and camera_id not in paths_by_camera
        if (new_stmaps or plates and lens.needs_remap) and lens_cache != camera_id:
            maps = lens.undistort_map()
            lens_cache = camera_id
        if new_stmaps:
            suffix = f"_{len(paths_by_camera) + 1:03}" if multiple_cameras else ""
            names = {
                "undistort": f"stmaps/undistort{suffix}.exr",
                "redistort": f"stmaps/redistort{suffix}.exr",
            }
            if progress:
                progress(Message("Расчёт карт дисторсии STMap"))
            _write_stmap(stage / names["undistort"], maps, lens.width, lens.height, cancel)
            _write_stmap(
                stage / names["redistort"], lens.redistort_map(cancel), lens.width, lens.height, cancel
            )
            paths_by_camera[camera_id] = names
        if stmaps:
            frame["stmaps"] = paths_by_camera[camera_id]
        if plates:
            source = frames_dir / frame["file_name"]
            plate_name = f"undistorted/{plate_prefix}{frame['index']:06}.png"
            if not source.is_file():
                raise RuntimeError(Message("Исходный кадр для экспорта отсутствует. {0}", source.name))
            image = None
            if lens.needs_remap or source.suffix.lower() != ".png":
                image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if image is None or image.shape[:2] != (lens.height, lens.width):
                    raise RuntimeError(Message("Размер исходного кадра не совпал с калибровкой. {0}", source.name))
                if lens.needs_remap:
                    image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
                _write_image(stage / plate_name, image, (cv2.IMWRITE_PNG_COMPRESSION, 2))
            else:
                shutil.copyfile(source, stage / plate_name)
            frame["undistorted_file"] = plate_name
            if live and time.monotonic() >= next_preview:
                caption = Message("Экспорт · кадр с исправленной дисторсией")
                index = frame.get("plate_index", frame["index"])
                if image is None:
                    live(JobFrame(index, caption))
                else:
                    step = max(1., max(image.shape[:2]) / 960)
                    size = tuple(round(side / step) for side in image.shape[1::-1])
                    thumb = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if step > 1 else image
                    ok, encoded = cv2.imencode(".png", thumb, (cv2.IMWRITE_PNG_COMPRESSION, 1))
                    if ok:
                        live(JobFrame(index, caption, png=encoded.tobytes()))
                next_preview = time.monotonic() + .28
            if progress and (frame_number == 1 or frame_number % 12 == 0 or frame_number == len(frames)):
                progress(Message("Кадры с исправленной дисторсией · {0}/{1}", frame_number, len(frames)))
    return artifacts


def _find_blender(blender):
    if blender is not None:
        path = Path(blender).expanduser()
        if not path.is_file():
            raise RuntimeError(Message("Исполняемый файл Blender не найден. {0}", path))
        return path.resolve()
    if BUNDLED_BLENDER.is_file():
        return BUNDLED_BLENDER
    executable = shutil.which("blender")
    if executable:
        return Path(executable)
    for var_name in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        base_dir = os.environ.get(var_name)
        if base_dir:
            foundation = Path(base_dir) / "Blender Foundation"
            matches = list(foundation.glob("Blender */blender.exe"))
            if matches:
                def release(path):
                    return tuple(
                        int(part) if part.isdigit() else 0
                        for part in path.parent.name.split()[-1].split(".")
                    )
                return max(matches, key=release)
    return None


def _run_process(command, log, cancel, *, label, env=None):
    _check_cancel(cancel)
    with log.open("wb") as stream:
        try:
            process = subprocess.Popen(
                command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            raise RuntimeError(Message("{0}. Не удалось запустить процесс. {1}", label, error)) from error
        while process.poll() is None:
            if cancel is None:
                time.sleep(0.12)
            elif cancel.wait(0.12):
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise InterruptedError(Message("Экспорт отменён."))
    if process.returncode != 0:
        content = log.read_text(encoding="utf-8", errors="replace").splitlines()[-18:]
        raise RuntimeError(Message("{0}. Процесс завершился с ошибкой.\n{1}", label, "\n".join(content)))


def _run_blender(blender, job, log, cancel):
    command = [
        str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
        "--python", str(Path(__file__).with_name("blender_export.py")), "--", str(job),
    ]
    _run_process(command, log, cancel, label=Message("Экспорт камеры в Blender"))


def export_shot(
    solution, frames_dir, out_dir, *, fps, blender=None, make_fbx=True, make_blend=True,
    make_ae=False, name=None, preferred_point_ids=(), undistort=False, stmaps=False,
    progress=None, cancel=None, alignment=None, make_cloud=False, cubes=(),
    geometry_splats=None, make_c4d=False, live=None, make_depth=False, mattes=(), matte_root=None,
):
    """Publish a new export folder after all requested files have been written."""
    _check_cancel(cancel)
    frames_dir, out_dir = Path(frames_dir).resolve(), Path(out_dir).resolve()
    try:
        rate = Fraction(fps)
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise RuntimeError(Message("Не удалось определить частоту кадров для экспорта.")) from error
    if rate <= 0 or float(rate) > 32767:
        raise RuntimeError(Message("Частота кадров для экспорта вне допустимого диапазона."))
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise RuntimeError(Message("Для экспорта выберите новую или пустую папку. {0}", out_dir))

    frames = [dict(frame) for frame in solution["frames"]]
    points = solution.get("points", [])
    reference_ids = {point["id"] for point in points if point.get("source") == "manual_2d"}
    if alignment is not None:
        for frame in frames:
            if frame.get("world_from_camera") is not None:
                frame["world_from_camera"] = alignment.world_pose(frame["world_from_camera"])
        if points:
            coordinates = alignment.world_points([p["xyz"] for p in points]).tolist()
            points = [dict(p, xyz=xyz) for p, xyz in zip(points, coordinates)]
        reference_ids.update(alignment.picks.values())
    cameras = {str(camera_id): camera for camera_id, camera in solution["cameras"].items()}
    image_size = tuple(map(int, solution["image_size"]))
    if not frames:
        raise RuntimeError(Message("В решении камеры нет кадров для экспорта."))

    lenses = {}
    if make_blend or make_fbx or make_ae or make_c4d or undistort or stmaps or make_depth or mattes:
        for camera_id, camera in cameras.items():
            lens = _lens(camera)
            if (lens.width, lens.height) != image_size:
                raise RuntimeError(Message("Для экспорта все кадры должны иметь одинаковое разрешение."))
            lenses[camera_id] = lens

    missing = []
    uncalibrated = 0
    shared_lens = next(iter(lenses)) if len(lenses) == 1 else None
    for index, frame in enumerate(frames):
        if frame["index"] != index or Path(frame["file_name"]).name != frame["file_name"]:
            raise RuntimeError(Message("Нарушены номера или имена кадров в решении камеры."))
        source_id = str(frame.get("camera_id"))
        if frame.get("world_from_camera") is None or source_id not in cameras:
            missing.append(index)
        frame["render_camera_id"] = source_id if source_id in lenses else shared_lens
        if (stmaps or undistort) and frame["render_camera_id"] is None:
            uncalibrated += 1

    first_plate = frames[0].get("plate_index", 0)
    warnings = []
    if missing and (make_fbx or make_blend):
        warnings.append(
            Message("FBX и BLEND пропущены. Для {0} из {1} кадров нет решения. Номера этих кадров сохранены в camera.json.", len(missing), len(frames))
        )
        make_fbx = make_blend = False
    if make_ae and len(missing) == len(frames):
        warnings.append(Message("Для камеры After Effects в этом диапазоне нет ни одного решённого кадра."))
        make_ae = False
    if uncalibrated:
        warnings.append(Message("У {0} кадров нет калибровки для исправления дисторсии.", uncalibrated))
        if make_ae and undistort:
            warnings.append(Message("В композиции After Effects фон можно добавить вручную. "
                            "Для автоматического подключения нужна полная исправленная последовательность."))
    if (make_fbx or make_blend or make_ae or make_c4d) and not (undistort or stmaps) and any(
        lens.needs_remap for lens in lenses.values()
    ):
        warnings.append(
            Message("Камера рассчитана для кадра с исправленной дисторсией. Включите экспорт "
            "исправленных кадров или STMap для точного наложения CG.")
        )
    blender_path = _find_blender(blender) if make_fbx or make_blend else None
    if (make_fbx or make_blend) and blender_path is None:
        warnings.append(Message("Blender не найден. Укажите путь к blender.exe в переменной SPLATS_BLENDER."))
        make_fbx = make_blend = False

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".shot-export-", dir=out_dir.parent) as temporary:
        temporary = Path(temporary)
        stage = temporary / "files"
        stage.mkdir()
        artifacts = {"json": "camera.json"}
        depth_data = matte_data = None
        geometry = None
        cube_geometry = None
        if cubes:
            cube_geometry = {"vertices": CUBE_VERTICES.tolist(), "faces": [list(f) for f in CUBE_FACES],
                             "objects": list(cubes)}
            old_name = all(obj.get("kind", "cube") == "cube" for obj in cube_geometry["objects"])
            artifacts["obj"] = "test_cubes.obj" if old_name else "scene_objects.obj"
            write_cube_obj(stage / artifacts["obj"], cube_geometry, metric=bool(alignment and alignment.unit))
        if make_cloud:
            if progress:
                progress(Message("Экспорт цветного облака"))
            artifacts["cloud"] = "scene_points.ply"
            geometry = export_cloud(solution, stage / artifacts["cloud"], temporary, splats=geometry_splats,
                                    alignment=alignment, run_process=_run_process, cancel=cancel)
            _check_cancel(cancel)
        if make_c4d:
            artifacts["cinema4d"] = "import_cinema4d.py"
            shutil.copyfile(Path(__file__).with_name("cinema4d_import.py"), stage / artifacts["cinema4d"])
        if (undistort or stmaps) and uncalibrated < len(frames):
            artifacts.update(_write_media(
                stage, frames_dir, frames, lenses, plates=undistort, stmaps=stmaps,
                progress=progress, cancel=cancel, plate_prefix="plate_" if make_c4d else "", live=live,
            ))
        if make_depth:
            from .depth import write_depth

            depth_data = write_depth(
                stage / "depth", temporary / "depth-render", frames_dir, frames, lenses, image_size,
                fps=rate, points=points, metric=bool(alignment and alignment.unit), progress=progress, cancel=cancel,
            )
            artifacts["depth"] = "depth"
        if mattes:
            from .matte import write_matte_sequences

            if any(not obj.matches(first_plate, first_plate + len(frames) - 1) for obj in mattes):
                raise RuntimeError(Message("Сначала рассчитайте матте для выбранного диапазона."))
            matte_data = write_matte_sequences(stage, matte_root, mattes, frames, lenses,
                                               frames_dir=frames_dir, progress=progress, cancel=cancel)
            artifacts["mattes"] = "mattes"

        if make_ae:
            if progress:
                progress(Message("Запись композиции After Effects"))
            artifacts["jsx"] = "camera.jsx"
            write_after_effects(
                stage / artifacts["jsx"], frames=frames, lenses=lenses, image_size=image_size,
                fps=rate, points=points, start_frame=first_plate,
                name=name or Path((solution.get("footage") or {}).get("source") or "Camera_track").stem,
                preferred_point_ids=set(preferred_point_ids) | reference_ids, cancel=cancel, alignment=alignment,
                cube_geometry=cube_geometry,
            )

        if make_fbx or make_blend:
            if progress:
                progress(Message("Запекание камеры в Blender"))
            images = None
            if make_blend and undistort:
                images = {"load": str(stage / frames[0]["undistorted_file"]),
                          "relative": "//" + frames[0]["undistorted_file"]}
            elif make_blend and not any(lens.needs_remap for lens in lenses.values()):
                image = frames_dir / frames[0]["file_name"]
                if image.is_file():
                    images = {"load": str(image)}
            if make_fbx:
                artifacts["fbx"] = "camera.fbx"
            if make_blend:
                artifacts["blend"] = "camera.blend"
            job_path = temporary / "blender.json"
            _dump_json(job_path, {
                "image_size": list(image_size),
                "fps": str(rate),
                "frames": [
                    {"c2w": frame["world_from_camera"],
                     "focal_px": lenses[frame["render_camera_id"]].focal_px}
                    for frame in frames
                ],
                "points": sorted(
                    points if make_blend else (point for point in points if point["id"] in reference_ids),
                    key=lambda point: (point["id"] not in reference_ids, -point.get("track_length", 0),
                                       point.get("error_px") or 0),
                )[:192],
                "reference_ids": sorted(reference_ids),
                "cloud": str(stage / artifacts["cloud"]) if "cloud" in artifacts else None,
                "test_cubes": cube_geometry,
                "display_unit": alignment.unit if alignment else None,
                "background": images,
                "blend_file": str(stage / artifacts["blend"]) if make_blend else None,
                "fbx_file": str(stage / artifacts["fbx"]) if make_fbx else None,
            })
            _run_blender(blender_path, job_path, temporary / "blender.log", cancel)
            for kind in ("fbx", "blend"):
                if kind in artifacts:
                    path = stage / artifacts[kind]
                    if not path.is_file() or path.stat().st_size == 0:
                        raise RuntimeError(Message("Blender не записал файл {0}.", path.name))

        _check_cancel(cancel)
        engines = installed_engines() if make_c4d else []
        if engines:
            artifacts["c4d"] = "camera.c4d"
        manifest = {
            "schema_version": 1,
            "image_size": list(image_size),
            "fps": str(rate),
            "frame_start": 0,
            "tracking_range": [first_plate, first_plate + len(frames) - 1],
            "frames_directory": str(frames_dir),
            "footage": solution.get("footage"),
            "axes": {
                "pose": "world_from_camera",
                "optical_camera": "X right, Y down, Z forward",
                "world_scale": "meters" if alignment and alignment.unit else "arbitrary",
                "pixel_center_of_first_sample": [0.5, 0.5],
            },
            **({"scene_alignment": alignment.metadata()} if alignment else {}),
            **({"scene_geometry": geometry} if geometry else {}),
            **({"test_cubes": cube_geometry} if cube_geometry else {}),
            **({"depth": depth_data} if depth_data else {}),
            **({"mattes": matte_data} if matte_data else {}),
            "coverage": {"total": len(frames), "registered": len(frames) - len(missing),
                         "unregistered_frame_indices": missing,
                         "unregistered_plate_indices": [first_plate + index for index in missing]},
            "cameras": cameras,
            "render_cameras": {camera_id: lens.render_info() for camera_id, lens in lenses.items()},
            "frames": frames,
            "points": points,
            "summary": solution.get("summary", {}),
            "splat_refinement": solution.get("splat_refinement"),
            "stmap_convention": {
                "channels": "R=U from left, G=V from bottom, B=0",
                "coordinates": "normalized input sample centers for each output pixel",
            } if "stmaps" in artifacts else None,
            "artifacts": artifacts,
            "warnings": warnings,
        }
        manifest_file = stage / artifacts["json"]
        _dump_json(manifest_file, manifest)
        if engines:
            if progress:
                progress(Message("Запись сцены Cinema 4D"))
            native = stage / artifacts["c4d"]
            if not save_native(engines, stage / artifacts["cinema4d"], manifest_file, native,
                               temporary / "cinema4d.log", cancel):
                del artifacts["c4d"]
                warnings.append(Message("Cinema 4D не записала файл .c4d. Откройте import_cinema4d.py "
                                        "через Script Manager в активированной Cinema 4D."))
                _dump_json(manifest_file, manifest)
        _check_cancel(cancel)
        if out_dir.is_dir():
            out_dir.rmdir()
        stage.rename(out_dir)
    return {**{kind: str(out_dir / rel) for kind, rel in artifacts.items()}, "warnings": warnings}
