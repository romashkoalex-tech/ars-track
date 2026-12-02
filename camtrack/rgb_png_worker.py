"""Run the native RGB PNG encoder for an unrectified footage branch."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .i18n import Message
from .project import check_cancel, write_json


WORKER_NAME = "ars-track-rgb-png.exe"
WORKER_PATH = Path(".runtime", "rgb-png", WORKER_NAME)
WORKER_BUILD = Path("rust-app", "target", "release", WORKER_NAME)
UNSUPPORTED_PLATE = 2


def find_worker():
    root = Path(__file__).resolve().parents[1]
    for relative in (WORKER_PATH, WORKER_BUILD):
        path = root / relative
        if path.is_file():
            return path
    return None


def write_original_rgb(stage, clip, first, last, frame_written, cancel):
    if clip.camera is not None or clip.image_reader is not None or (worker := find_worker()) is None:
        return False

    project = clip.project
    frames = [{"index": index, "path": str(project.frame_path(index).absolute())}
              for index in range(first, last + 1)]
    check_cancel(cancel)
    with TemporaryDirectory(prefix="rgb-png-", dir=stage.parent) as temporary:
        job = Path(temporary)
        output = job / "frames"
        request = job / "request.json"
        log = job / "error.log"
        write_json(request, {"size": project.image_size, "destination": str(output.absolute()), "frames": frames})
        with log.open("wb") as errors:
            check_cancel(cancel)
            try:
                process = subprocess.Popen([str(worker), str(request.absolute())], stdin=subprocess.DEVNULL,
                                           stdout=subprocess.DEVNULL, stderr=errors,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError:
                return False
            with process:
                index = first
                try:
                    while True:
                        check_cancel(cancel)
                        try:
                            code = process.wait(timeout=0.05)
                        except subprocess.TimeoutExpired:
                            code = None
                        # The worker renames each completed frame into place in sequence.
                        while index <= last and (output / f"{index:06d}.png").is_file():
                            frame_written(index - first + 1)
                            index += 1
                        if code is not None:
                            break
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
        check_cancel(cancel)
        if code == UNSUPPORTED_PLATE:
            return False
        if code != 0:
            detail = log.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(Message("Ошибка {0}. {1}", worker.name, detail or Message("код {0}", code)))
        if index <= last:
            raise RuntimeError(Message("Не удалось сохранить изображение: {0}", f"{index:06d}.png"))
        output.rename(stage)
    return True
