from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / ".runtime"
BUNDLED_BLENDER = RUNTIME / "blender" / "blender.exe"


def _find(name: str, *candidates: Path) -> Path | None:
    explicit = os.environ.get(f"SPLATS_{name.upper()}")
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path.resolve()
    for path in candidates:
        if path.is_file():
            return path.resolve()
    system_path = shutil.which(name)
    if system_path:
        return Path(system_path).resolve()
    if sys.platform == "darwin":
        for prefix in (Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
            if (path := prefix / name).is_file():
                return path.resolve()
    return None


def _native_bin(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def app_worker_python() -> str:
    """Use the console sibling of the GUI interpreter for redirected worker logs."""
    current = Path(sys.executable)
    if current.name.lower() == "pythonw.exe":
        console = current.with_name("python.exe")
        if console.is_file():
            return str(console)
    return sys.executable


def find_ffmpeg() -> Path | None:
    return _find("ffmpeg", RUNTIME / "ffmpeg" / "bin" / _native_bin("ffmpeg"))


def find_ffprobe() -> Path | None:
    ffmpeg = find_ffmpeg()
    name = _native_bin("ffprobe")
    adjacent = ffmpeg.with_name(name) if ffmpeg else RUNTIME / "ffmpeg" / "bin" / name
    return _find("ffprobe", adjacent)


def find_colmap() -> Path | None:
    return _find("colmap", RUNTIME / "colmap" / "bin" / _native_bin("colmap"))


def find_blender() -> Path | None:
    vendor = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
    builds = sorted(vendor.glob("Blender */blender.exe"), reverse=True)
    return _find("blender", BUNDLED_BLENDER, *builds)


def find_brush(root: Path = ROOT) -> Path | None:
    override = os.environ.get("BRUSH_EXECUTABLE")
    if override and (path := Path(override).expanduser()).is_file():
        return path.resolve()
    directory = Path(root) / ".runtime" / "brush"
    names = ("brush_app.exe", "brush.exe") if os.name == "nt" else ("brush_app", "brush", "brush-app")
    for name in names:
        if (path := directory / name).is_file():
            return path.resolve()
    for name in names:
        if executable := shutil.which(name):
            return Path(executable).resolve()
    return None


def find_spirula(root: Path = ROOT) -> Path | None:
    override = os.environ.get("SPIRULA_EXECUTABLE")
    if override and (path := Path(override).expanduser()).is_file():
        return path.resolve()
    directory = Path(root) / ".runtime" / "spirula"
    bundle = Path("Spirula Studio.app/Contents/MacOS/spirula")
    candidates = [directory / _native_bin("spirula")]
    if sys.platform == "darwin":
        candidates.extend((directory / bundle, Path("/Applications") / bundle))
    return _find("spirula", *candidates)


def find_runtime_python(role: str, *, root: Path = ROOT, venv: str | None = None,
                        packages: tuple[str, ...] = ()) -> Path | None:
    runtime = Path(root) / ".runtime"
    for environment in (runtime / role, runtime / (venv or f"{role}-venv")):
        if os.name == "nt":
            interpreters = ("python.exe", "Scripts/python.exe")
            sites = (environment / "Lib/site-packages",)
        else:
            interpreters = ("bin/python3", "bin/python", "python3")
            sites = environment.glob("lib/python*/site-packages")
        if any(all((site / name).is_dir() for name in packages) for site in sites):
            for relative in interpreters:
                if (python := environment / relative).is_file():
                    # Following the executable symlink would bypass the virtual environment.
                    return python.absolute()
    return None


def pass_site_packages(python: Path) -> Path:
    """Locate wheel files beside a portable interpreter or inside a virtual environment."""
    home = python.parent
    if home.name.casefold() == "scripts":
        home = home.parent
    return home / "Lib" / "site-packages"


def find_pass_python(root: Path = ROOT, *, packages: tuple[str, ...] = ()) -> Path | None:
    runtime = root / ".runtime"
    for python in (runtime / "passes-venv/Scripts/python.exe", runtime / "passes/python.exe"):
        site = pass_site_packages(python)
        if python.is_file() and site.is_dir() and all((site / package).is_dir() for package in packages):
            return python
    return None
