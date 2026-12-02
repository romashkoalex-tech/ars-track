"""Save a native scene when a local Cinema 4D license is ready for unattended use."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from .i18n import Message


def installed_engines():
    override = os.environ.get("SPLATS_C4DPY")
    folder = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
    def version(exe):
        return tuple(map(int, re.findall(r"\d+", exe.parent.name)))
    found = sorted(folder.glob("Maxon Cinema 4D */c4dpy.exe"), key=version, reverse=True)
    candidates = [override, shutil.which("c4dpy"), *found]
    return list(dict.fromkeys(Path(p).resolve() for p in candidates if p and Path(p).is_file()))


def _native_scene(engine, script, manifest, output, log, cancel):
    command = [str(engine), str(script), str(manifest), str(output)]
    start = time.monotonic()
    ready = False
    with log.open("wb") as stream, subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            while process.poll() is None:
                if cancel is not None and cancel.wait(.2):
                    raise InterruptedError(Message("Экспорт отменён."))
                if cancel is None:
                    time.sleep(.2)
                if not ready:
                    with log.open("rb") as reader:
                        reader.seek(max(0, log.stat().st_size - 8192))
                        tail = reader.read().lower()
                    ready = b"splats_c4d_ready" in tail
                    if not ready and (b"enter the license method" in tail or time.monotonic() - start > 60):
                        return False
                if time.monotonic() - start > 900:
                    return False
            return process.returncode == 0 and output.is_file() and output.stat().st_size > 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def save_native(engines, script, manifest, output, log, cancel):
    for engine in engines:
        try:
            if _native_scene(engine, script, manifest, output, log, cancel):
                return True
        except InterruptedError:
            raise
        except OSError:
            pass
        output.unlink(missing_ok=True)
    return False
