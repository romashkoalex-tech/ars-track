"""Build the Windows ZIP using the installed wheel records and verified vendor releases.

Run with .runtime/splat-venv/Scripts/python.exe packaging/build_portable.py.
"""

import argparse
import base64
import csv
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import runpy
import shutil
import subprocess
import sys
from tarfile import open as open_tar
import tempfile
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
BRAND = runpy.run_path(str(ROOT / "camtrack/__init__.py"))
VERSION = BRAND["__version__"]
PRODUCT = f"ARS_Track-{VERSION}"
RGB_PNG_WORKER = "ars-track-rgb-png"
GSPLAT_PYTHON_VERSION = "3.10.22"
GSPLAT_PYTHON = f"cpython-{GSPLAT_PYTHON_VERSION}+20261003-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
GSPLAT_WHEEL = "gsplat-1.5.3+pt24cu124-cp310-cp310-win_amd64.whl"
ASSETS = {
    "brush-app-v0.3.0.zip": (
        "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-x86_64-pc-windows-msvc.zip",
        "b68e3e9cf052d51bf3ee30776fa5a364de7f2ba13b58443128ff797bb7bcfcd6"),
    "spirula-2026.11.27-windows-vulkan-x86_64.zip": (
        "https://github.com/harry7557558/spirula-studio/releases/download/v2026.11.27/spirula-2026.11.27-windows-vulkan-x86_64.zip",
        "0b728d3dcb50a1f1569dd2b64d5de18ffcf3905932908d52a4b723cdd5b54236"),
    "spirula-2026.11.27-LICENSE.txt": (
        "https://raw.githubusercontent.com/harry7557558/spirula-studio/v2026.11.27/LICENSE",
        "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"),
    "uv-0.13.9-win64.zip": (
        "https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-pc-windows-msvc.zip",
        "edd61f7f5728a56cc62455386661860bdfc7bab65872f39b0c25bdcc1d8e1beb"),
    "python-3.12.9-embed-amd64.zip": (
        "https://www.python.org/ftp/python/3.12.9/python-3.12.9-embed-amd64.zip",
        "615861fb801e8b04c847598db4e1e46e4b046295017caa37cb5486dde72b5865"),
    "blender-5.2.0-windows-x64.zip": (
        "https://download.blender.org/release/Blender5.2/blender-5.2.0-windows-x64.zip",
        "2d184b626c001692c362291911293b6a297179d618d95e9e9192c3a80318adc4"),
    "colmap-4.2.1-windows-cuda.zip": (
        "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip",
        "e9c5cbd84c2ea986d2e970a2473fc2d2e6b34a2cdcf5d3df2765c319a63af881"),
    "COLMAP-COPYING.txt": (
        "https://raw.githubusercontent.com/colmap/colmap/4.2.1/COPYING.txt",
        "ab30dabb4f0a6731f980108f57aa160cc8f5cebae6984e01a5d109df99669233"),
    GSPLAT_PYTHON: (
        "https://github.com/astral-sh/python-build-standalone/releases/download/20261003/"
        + GSPLAT_PYTHON.replace("+", "%2B"),
        "0ce921091537e76b871333be49fe225940854c17a21be914b792470716abb2a0"),
    GSPLAT_WHEEL: (
        "https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/"
        + GSPLAT_WHEEL.replace("+", "%2B"),
        "62fae62e2cf233233527ba890fd322825476118edd4bd27a4e6cb36b1723003e"),
    "ffmpeg-8.1.3-win64-lgpl-shared.zip": (
        "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-24-12-41/"
        "ffmpeg-n8.1.3-41-ga8029b6528-win64-lgpl-shared-8.1.zip",
        "dbed3e64d68de76472bf2cd0b0f3250384fb96bac14b635a708e998f6e1d6996"),
}
SAM2_SOURCE = "https://github.com/facebookresearch/sam2/archive/2b90b9f5ceec907a1c18123530e92e794ad901a4.zip"
VIDEO_DEPTH_RELEASE = "Video-Depth-Anything-4f5ae23172ba60fd7bc11ef671cca678842c7072"
PASS_MODELS = ("sam2.1_hiera_tiny.pt", "video_depth_anything_vits.pth")
PASS_ASSETS = {
    PASS_MODELS[0]: (
        "https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/"
        "de431c4043854a71d8101e17995dfe596bf101a5/sam2.1_hiera_tiny.pt",
        "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"),
    PASS_MODELS[1]: (
        "https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/"
        "256875362cff76724b920335dfb4b29dd611f66e/video_depth_anything_vits.pth",
        "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609"),
    f"{VIDEO_DEPTH_RELEASE.lower()}.zip": (
        "https://codeload.github.com/DepthAnything/Video-Depth-Anything/zip/"
        "4f5ae23172ba60fd7bc11ef671cca678842c7072",
        "012dc88e5feb7e51f5794f9b8013f4c786aa3d61c60b8e0c3c5a45e1e0feb7c5"),
}
PASS_REQUIREMENTS = (
    "SAM-2==1.0", "torch==2.8.0+cu128", "torchvision==0.23.0+cu128", "numpy==2.2.6",
    "opencv-python-headless==4.13.0.92", "PyMatting==1.1.16", "easydict==1.13", "einops==0.8.2",
)
RVM_REQUIREMENTS = (
    ("rvm", "onnxruntime==1.22.1"),
    ("rvm-gpu", "onnxruntime-gpu==1.22.0"),
)
GSPLAT_REQUIREMENTS = (
    "gsplat==1.5.3+pt24cu124", "torch==2.4.1+cu124", "numpy==2.2.6",
    "opencv-python-headless==4.13.0.92", "plyfile==1.1.3", "packaging==26.2", "setuptools==81.0.0",
)
GSPLAT_BLACKWELL_REQUIREMENTS = (
    "gsplat==1.5.3", "torch==2.8.0+cu128", "numpy==2.2.6",
    "opencv-python-headless==4.13.0.92", "plyfile==1.1.3", "packaging==26.4", "setuptools==84.2.1",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def vendor_asset(cache, name, releases=ASSETS):
    url, expected = releases[name]
    for directory in dict.fromkeys((cache, RUNTIME / "downloads", RUNTIME / "models", RUNTIME / "brush")):
        path = directory / name
        if path.is_file() and sha256(path) == expected:
            return path
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        download = Path(temporary) / name
        print(f"Downloading {name}", flush=True)
        with urlopen(url, timeout=90) as source, download.open("wb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        if sha256(download) != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        return download.replace(cache / name)


def required_distributions(site, requirements, *, marker_environment=None):
    installed = {canonicalize_name(d.metadata["Name"]): d
                 for d in metadata.distributions(path=[str(site)])}
    pending = [Requirement(name) for name in requirements]
    selected, visited = {}, set()
    while pending:
        req = pending.pop()
        key = canonicalize_name(req.name)
        dist = installed.get(key)
        if dist is None or not req.specifier.contains(dist.version, prereleases=True):
            setup = "Setup-Passes.ps1" if site.parent.parent.name == "passes-venv" else "Setup.ps1"
            raise RuntimeError(f"Missing {req} in {site}. Run {setup} for the full installation.")
        selected[key] = dist
        for extra in req.extras | {""}:
            if (key, extra) in visited:
                continue
            visited.add((key, extra))
            for declaration in dist.requires or ():
                dep = Requirement(declaration)
                if dep.marker is None or dep.marker.evaluate({**(marker_environment or {}), "extra": extra}):
                    pending.append(dep)
    return [selected[key] for key in sorted(selected)]


def copy_wheels(bundle, target, site, requirements, *, accept=lambda _: True, marker_environment=None):
    versions = []
    for dist in required_distributions(site, requirements, marker_environment=marker_environment):
        versions.append(f'{dist.metadata["Name"]} {dist.version}')
        records, record_name = [], None
        if not dist.files:
            raise ValueError(f"No wheel RECORD for {dist.metadata['Name']}")
        for entry in sorted(dist.files):
            # Some Windows wheel installers use backslashes in RECORD, including
            # entries for generated launchers and Jupyter data outside site-packages.
            name = PurePosixPath(str(entry).replace("\\", "/"))
            if (name.is_absolute() or ".." in name.parts or ":" in str(name)
                    or "__pycache__" in name.parts):
                continue
            if name.suffix in (".pyc", ".pyo") or name.name in ("direct_url.json", "uv_cache.json"):
                continue
            if name.name == "RECORD" and name.parent.name.endswith(".dist-info"):
                record_name = name
                continue
            if not accept(name):
                continue
            source = site.joinpath(*name.parts).resolve(strict=True)
            if not source.is_relative_to(site):
                raise ValueError(f"Wheel entry outside site-packages: {name}")
            size = source.stat().st_size
            checksum = hashlib.sha256()
            with source.open("rb") as reader, bundle.open(
                f"{target}/{name}", "w", force_zip64=size >= 1024 ** 3
            ) as writer:
                for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                    checksum.update(chunk)
                    writer.write(chunk)
            digest = base64.urlsafe_b64encode(checksum.digest()).rstrip(b"=").decode("ascii")
            if entry.hash and (entry.hash.mode != "sha256" or entry.hash.value != digest):
                raise ValueError(f"Installed file differs from its wheel RECORD: {name}")
            records.append((str(name), f"sha256={digest}", size))
        if record_name is None:
            raise ValueError(f"Missing RECORD for {dist.metadata['Name']}")
        rows = io.StringIO(newline="")
        csv.writer(rows, lineterminator="\n").writerows([*records, (str(record_name), "", "")])
        bundle.writestr(f"{target}/{record_name}", rows.getvalue())
    return versions


def copy_archive(bundle, source, target, *, strip_root=False, accept=lambda _: True, root_name=None):
    with ZipFile(source) as upstream:
        for info in upstream.infolist():
            if info.is_dir():
                continue
            path = PurePosixPath(info.filename.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts or ":" in str(path):
                raise ValueError(f"Unexpected vendor path {path}")
            if strip_root:
                if root_name is not None and path.parts[0] != root_name:
                    raise ValueError(f"Unexpected vendor archive root: {path.parts[0]}")
                path = path.relative_to(path.parts[0])
            if accept(path):
                with upstream.open(info) as reader, bundle.open(f"{target}/{path}", "w") as writer:
                    shutil.copyfileobj(reader, writer, 1024 * 1024)


def copy_python(bundle, target, python_zip, *, app_imports):
    copy_archive(bundle, python_zip, target, accept=lambda p: p.name != "python312._pth"
                 and not p.name.lower().startswith("vcruntime140"))
    paths = ["python312.zip", ".", r"Lib\site-packages"]
    if app_imports:
        paths.append(r"..\..")
    bundle.writestr(f"{target}/python312._pth", "\r\n".join([*paths, ""]))


def torch_runtime_file(path):
    # PyTorch ships a build SDK alongside the DLLs used by the precompiled kernels.
    return (path.parts[:2] != ("torch", "include")
            and not (path.parts[:2] == ("torch", "lib") and path.suffix.lower() == ".lib"))


def copy_gsplat(bundle, runtime, assets):
    print("Packing the offline gsplat CUDA runtime", flush=True)
    target = f"{runtime}/gsplat"
    executable_files = {"python.exe", "python3.dll", "python310.dll", "LICENSE.txt", "vcruntime140_threads.dll"}
    with open_tar(assets[GSPLAT_PYTHON], "r:gz") as source:
        for member in source:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if not path.parts or path.parts[0] != "python" or ".." in path.parts or ":" in member.name or "\\" in member.name:
                raise ValueError(f"Unexpected gsplat Python archive path: {member.name}")
            path = path.relative_to("python")
            if not path.parts or (len(path.parts) == 1 and path.name not in executable_files):
                continue
            if len(path.parts) > 1 and (path.parts[0] not in ("Lib", "DLLs") or path.parts[:2] == ("Lib", "site-packages")):
                continue
            with source.extractfile(member) as reader, bundle.open(f"{target}/{path}", "w") as writer:
                shutil.copyfileobj(reader, writer, 1024 * 1024)
    bundle.writestr(f"{target}/python310._pth", "\r\n".join([".", "DLLs", "Lib", r"Lib\site-packages", r"..\..", ""]))
    site = RUNTIME / "gsplat-venv" / "Lib/site-packages"
    if not (site / "gsplat" / "csrc.pyd").is_file():
        raise RuntimeError("The precompiled gsplat CUDA kernels are missing. Run Setup.ps1 before packaging.")
    markers = {"python_version": "3.10", "python_full_version": GSPLAT_PYTHON_VERSION}
    return copy_wheels(bundle, f"{target}/Lib/site-packages", site, GSPLAT_REQUIREMENTS,
                       accept=torch_runtime_file, marker_environment=markers)


def copy_blackwell_gsplat(bundle, runtime, python_zip):
    site = RUNTIME / "gsplat-blackwell-venv" / "Lib/site-packages"
    if not any((site / "gsplat").glob("csrc*.pyd")):
        raise RuntimeError("Install the compiled sm_120 wheel using Setup.ps1 -GsplatBlackwellWheel before packaging.")
    print("Packing the offline gsplat runtime for Blackwell (sm_120)", flush=True)
    target = f"{runtime}/gsplat-blackwell"
    copy_python(bundle, target, python_zip, app_imports=True)
    return copy_wheels(bundle, f"{target}/Lib/site-packages", site, GSPLAT_BLACKWELL_REQUIREMENTS,
                       accept=torch_runtime_file)


def copy_passes(bundle, runtime, assets):
    print("Packing the offline depth and matte runtime", flush=True)
    target = f"{runtime}/passes"
    site = RUNTIME / "passes-venv" / "Lib/site-packages"
    sam_info = metadata.PathDistribution(site / "sam_2-1.0.dist-info")
    source = json.loads(sam_info.read_text("direct_url.json") or "{}")
    if source.get("url") != SAM2_SOURCE:
        raise RuntimeError("Install the pinned SAM 2 release using Setup-Passes.ps1 before packaging.")
    copy_python(bundle, target, assets["python-3.12.9-embed-amd64.zip"], app_imports=True)
    versions = copy_wheels(bundle, f"{target}/Lib/site-packages", site, PASS_REQUIREMENTS, accept=torch_runtime_file)
    for name in PASS_MODELS:
        bundle.write(assets[name], f"{runtime}/models/{name}")
    copy_archive(bundle, assets[f"{VIDEO_DEPTH_RELEASE.lower()}.zip"], f"{runtime}/video-depth",
                 strip_root=True, root_name=VIDEO_DEPTH_RELEASE,
                 accept=lambda p: str(p) == "LICENSE" or
                 (p.parts[0] in ("video_depth_anything", "utils") and p.suffix == ".py"))
    return versions


def build_launcher(folder):
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    attributes = folder / "ProductInfo.cs"
    attributes.write_text(
        "using System.Reflection;\n"
        f'[assembly: AssemblyTitle("{BRAND["APP_NAME"]}")]\n'
        f'[assembly: AssemblyProduct("{BRAND["APP_NAME"]}")]\n'
        f'[assembly: AssemblyCompany("{BRAND["APP_AUTHOR"]}")]\n'
        f'[assembly: AssemblyVersion("{VERSION}.0")]\n'
        f'[assembly: AssemblyInformationalVersion("{VERSION}")]\n',
        encoding="utf-8-sig",
    )
    output = folder / "ARS_Track.exe"
    subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                    "/reference:System.Windows.Forms.dll", f'/win32icon:{BRAND["APP_ICON"]}',
                    f"/out:{output}", str(ROOT / "packaging/Launcher.cs"), str(attributes)], check=True)
    return output


def build_rgb_png_worker():
    rust = ROOT / "rust-app"
    target = rust / "target"
    cargo = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(rust / "build.ps1")]
    print("Building the Rust RGB PNG encoder", flush=True)
    subprocess.run([*cargo, "build", "--release", "--locked", "--bin", RGB_PNG_WORKER,
                    "--target-dir", str(target)], check=True)
    version = subprocess.check_output([*cargo, "-vV"], encoding="utf-8")
    host = next(line.removeprefix("host: ") for line in version.splitlines() if line.startswith("host: "))
    dependencies = json.loads(subprocess.check_output(
        [*cargo, "metadata", "--locked", "--format-version", "1", "--filter-platform", host],
        encoding="utf-8",
    ))["packages"]
    return target / "release" / f"{RGB_PNG_WORKER}.exe", dependencies


def build(archive, assets, *, with_passes=False, with_rvm=False, with_blackwell_gsplat=False,
          compression=ZIP_DEFLATED):
    runtime = f"{PRODUCT}/.runtime"
    versions = []
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    python_zip = assets["python-3.12.9-embed-amd64.zip"]
    blender_zip = assets["blender-5.2.0-windows-x64.zip"]
    rgb_png_worker, rust_dependencies = build_rgb_png_worker()
    with ZipFile(archive, "w", compression=compression, compresslevel=1) as bundle:
        launcher = build_launcher(archive.parent)
        bundle.write(launcher, f"{PRODUCT}/{launcher.name}")
        bundle.write(rgb_png_worker, f"{runtime}/rgb-png/{rgb_png_worker.name}")
        for dependency in rust_dependencies:
            if dependency["source"] is None:
                continue
            name = f'{dependency["name"]}-{dependency["version"]}'
            source = Path(dependency["manifest_path"]).parent
            for notice in sorted(source.iterdir()):
                if notice.is_file() and notice.name.upper().startswith(("LICENSE", "UNLICENSE", "COPYING", "NOTICE")):
                    bundle.write(notice, f"{runtime}/rgb-png/licenses/{name}/{notice.name}")
        guide_readme = (ROOT / "docs/workflow.md").read_text(encoding="utf-8")
        bundle.writestr(f"{PRODUCT}/README.md", guide_readme.replace("](../output/pdf/", "](output/pdf/"))
        bundle.write(ROOT / "THIRD_PARTY.md", f"{PRODUCT}/THIRD_PARTY.md")
        bundle.write(ROOT / "docs/guide/Roboto-LICENSE.txt", f"{PRODUCT}/docs/guide/Roboto-LICENSE.txt")
        for language in ("ru", "en"):
            guide = BRAND["guide_path"](language)
            bundle.write(guide, f"{PRODUCT}/{guide.relative_to(ROOT).as_posix()}")
        bundle.write(ROOT / "Setup-Passes.ps1", f"{PRODUCT}/Setup-Passes.ps1")
        bundle.write(ROOT / "Setup-SAM31.ps1", f"{PRODUCT}/Setup-SAM31.ps1")
        bundle.write(ROOT / "Setup-RVM.ps1", f"{PRODUCT}/Setup-RVM.ps1")
        bundle.write(ROOT / "Setup-Sky.ps1", f"{PRODUCT}/Setup-Sky.ps1")
        bundle.write(BRAND["APP_ICON"], f"{PRODUCT}/camtrack/assets/ars-track.ico")
        package = ROOT / "camtrack"
        bundle.write(package / "assets/splash-city.jpg", f"{PRODUCT}/camtrack/assets/splash-city.jpg")
        for source in sorted(package.rglob("*")):
            if source.is_file() and (source.suffix in (".py", ".jsx") or source == package / "assets/ui-profile.json"):
                bundle.write(source, f"{PRODUCT}/camtrack/{source.relative_to(package).as_posix()}")
        for role, env, deps in (("app", "venv", requirements),
                                ("renderer", "splat-venv", ["open3d==0.20.0"])):
            print(f"Packing Python and {role} libraries", flush=True)
            target = f"{runtime}/{role}"
            # The Open3D runtime runs the app's mesh worker as a Python module.
            copy_python(bundle, target, python_zip, app_imports=True)
            versions.extend(copy_wheels(bundle, f"{target}/Lib/site-packages",
                                        RUNTIME / env / "Lib/site-packages", deps))
        versions.extend(copy_gsplat(bundle, runtime, assets))
        if with_blackwell_gsplat:
            versions.extend(copy_blackwell_gsplat(bundle, runtime, python_zip))
        if with_passes:
            versions.extend(copy_passes(bundle, runtime, assets))
        if with_rvm:
            print("Packing RVM CPU and CUDA inference libraries", flush=True)
            for role, onnxruntime in RVM_REQUIREMENTS:
                target = f"{runtime}/{role}"
                copy_python(bundle, target, python_zip, app_imports=True)
                versions.extend(copy_wheels(bundle, f"{target}/Lib/site-packages",
                                            RUNTIME / f"{role}-venv" / "Lib/site-packages",
                                            [onnxruntime, "numpy==1.26.4", "opencv-python-headless==4.11.0.86"]))

        print("Packing FFmpeg, COLMAP, Spirula, Brush and uv", flush=True)
        copy_archive(bundle, assets["brush-app-v0.3.0.zip"], f"{runtime}/brush")
        copy_archive(bundle, assets["spirula-2026.11.27-windows-vulkan-x86_64.zip"], f"{runtime}/spirula")
        bundle.write(assets["spirula-2026.11.27-LICENSE.txt"], f"{runtime}/spirula/LICENSE.txt")
        copy_archive(bundle, assets["uv-0.13.9-win64.zip"], f"{runtime}/uv",
                     accept=lambda p: p.name in ("uv.exe", "LICENSE-APACHE", "LICENSE-MIT"))
        copy_archive(bundle, assets["ffmpeg-8.1.3-win64-lgpl-shared.zip"], f"{runtime}/ffmpeg",
                     strip_root=True, accept=lambda p: p.name in ("ffmpeg.exe", "ffprobe.exe", "LICENSE.txt")
                     or p.parts[0] == "presets" or (p.parts[0] == "bin" and p.suffix == ".dll"))
        copy_archive(bundle, assets["colmap-4.2.1-windows-cuda.zip"], f"{runtime}/colmap",
                     accept=lambda p: p.name == "colmap.exe" or p.suffix == ".dll")
        bundle.write(assets["COLMAP-COPYING.txt"], f"{runtime}/colmap/COPYING.txt")
        print("Packing portable Blender and app-local Visual C++ libraries", flush=True)
        copy_archive(bundle, blender_zip, f"{runtime}/blender", strip_root=True,
                     accept=lambda p: p.suffix.lower() != ".pdb")
        crt_folders = ["app", "renderer", "gsplat", "spirula", "brush", "colmap/bin"]
        if with_blackwell_gsplat:
            crt_folders.append("gsplat-blackwell")
        if with_passes:
            crt_folders.append("passes")
        if with_rvm:
            crt_folders.extend(role for role, _ in RVM_REQUIREMENTS)
        with ZipFile(blender_zip) as blender:
            for member in blender.namelist():
                path = PurePosixPath(member)
                if (path.parent.name != "blender.crt" or path.suffix != ".dll"
                        or not path.name.startswith(("concrt140", "msvcp140", "vcruntime140"))):
                    continue
                data = blender.read(member)
                for folder in crt_folders:
                    bundle.writestr(f"{runtime}/{folder}/{path.name}", data)
        # Both native dependency trees import Microsoft's OpenMP runtime. Its signed
        # app-local copy is part of the PySide6 wheel verified above.
        openmp = RUNTIME / "venv/Lib/site-packages/PySide6/vcomp140.dll"
        for folder in [folder for folder in crt_folders if folder not in ("app", "brush")]:
            bundle.write(openmp, f"{runtime}/{folder}/{openmp.name}")
        releases = {**ASSETS, **PASS_ASSETS} if with_passes else ASSETS
        notice = [
            f"{BRAND['APP_NAME']} {VERSION} — Windows x64",
            "Upstream components, releases and SHA-256", "",
            *(f"{name}\n{url}\n{digest}" for name, (url, digest) in releases.items()),
            "", "Python distributions; license files are kept in their package directories.",
            *sorted(set(versions), key=str.casefold),
            "", "Open3D 0.20.0 Windows Vulkan wheel",
            "https://github.com/isl-org/Open3D/releases/tag/v0.20.0",
            "Blender source: https://projects.blender.org/blender/blender/src/tag/v5.2.0",
            "FFmpeg source: https://github.com/FFmpeg/FFmpeg/commit/a8029b6528",
            "Spirula source: https://github.com/harry7557558/spirula-studio/tree/v2026.11.27",
            "Rust RGB PNG encoder dependency licenses: .runtime/rgb-png/licenses/",
        ]
        if with_passes:
            notice.append(f"SAM 2 source: {SAM2_SOURCE}")
        if with_rvm:
            notice.append("RVM MobileNetV3 model release: https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0")
        bundle.writestr(f"{PRODUCT}/THIRD-PARTY.txt", "\r\n".join(notice) + "\r\n")
        names = []
        for name in bundle.namelist():
            path = PurePosixPath(name)
            if path.parts[0] != PRODUCT or ".." in path.parts or ":" in name or "\\" in name:
                raise ValueError(f"Unexpected Windows archive path: {name}")
            names.append(name.casefold())
        if len(names) != len(set(names)):
            raise ValueError("Duplicate Windows paths in the distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor-dir", type=Path, default=RUNTIME / "downloads")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--with-passes", action="store_true", help="Bundle depth and matte models and their runtime for offline use.")
    parser.add_argument("--with-blackwell-gsplat", action="store_true", help="Bundle the compiled gsplat runtime for sm_120.")
    options = parser.parse_args()
    if (sys.platform != "win32" or sys.version_info[:2] != (3, 12)
            or platform.machine().lower() not in {"amd64", "x86_64"}):
        parser.error("Use the Windows x64 Python 3.12 from the full local installation.")
    releases = {**ASSETS, **PASS_ASSETS} if options.with_passes else ASSETS
    assets = {name: vendor_asset(options.vendor_dir, name, releases) for name in releases}
    destination = options.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    name = f"{PRODUCT}-Windows-x64.zip"
    with tempfile.TemporaryDirectory(dir=destination) as staging:
        archive = Path(staging) / name
        build(archive, assets, with_passes=options.with_passes, with_blackwell_gsplat=options.with_blackwell_gsplat)
        digest = sha256(archive)
        checksum = archive.with_name(name + ".sha256")
        checksum.write_text(f"{digest}  {name}\n", encoding="ascii")
        os.replace(archive, destination / name)
        os.replace(checksum, destination / checksum.name)
    print(f"{destination / name}\nSHA-256 {digest}", flush=True)


if __name__ == "__main__":
    main()
