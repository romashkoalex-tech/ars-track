"""Build the Windows x64 installer with Inno Setup 7 and the portable release payload."""

import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from build_portable import ASSETS, PASS_ASSETS, PRODUCT, ROOT, RUNTIME, VERSION, build, sha256, vendor_asset


def compile_installer(payload, compiler, destination):
    output = destination.parent
    name = f"{PRODUCT}-Windows-x64"
    template = ROOT / "packaging" / "windows_installer.iss"
    script = payload.parent / template.name
    script.write_text(template.read_text(encoding="utf-8"), encoding="utf-8-sig")
    with TemporaryDirectory(prefix="installer-", dir=output, ignore_cleanup_errors=True) as release_folder:
        release = Path(release_folder).resolve()
        subprocess.run([str(compiler.resolve()), "/Qp", f"/DBuildVersion={VERSION}",
                        f"/DPayloadDir={payload}", f"/O{release}", str(script)], check=True)
        installer = release / f"{name}-Setup.exe"
        volumes = sorted(release.glob(f"{installer.stem}-*.bin"))
        if not installer.is_file() or not volumes:
            raise RuntimeError("Inno Setup did not produce the installer and its data volumes.")
        checksums = [f"{sha256(path)}  {path.name}" for path in (installer, *volumes)]
        (release / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="ascii")
        (release / "INSTALL.txt").write_text(
            f"AR:S_Track {VERSION} for Windows x64\n\n"
            f"Download {installer.name} and all of its .bin files to one folder.\n"
            f"Leave the file names as published, then run {installer.name}.\n\n"
            "Setup installs for the current Windows user and adds ARS Track to the Start menu.\n"
            "To open a previous project, keep its media and working files together and open project.json.\n"
            "Select Settings > Language > English to switch the application interface.\n"
            "To verify the download, compare the installer and volume hashes with SHA256SUMS.txt.\n",
            encoding="utf-8",
        )
        (release / "УСТАНОВКА.txt").write_text(
            f"AR:S_Track {VERSION} для Windows x64\n\n"
            f"Перенесите всю папку на другой компьютер и запустите {installer.name}.\n"
            "Файлы BIN должны лежать рядом с установочным EXE.\n\n"
            "Установка выполняется для текущего пользователя. Ярлык ARS Track появится в меню «Пуск».\n"
            "Новые проекты, созданные через ярлык, по умолчанию сохраняются в Документы\\ARS_Track\\Projects.\n"
            "Для переноса существующего проекта скопируйте всю его папку и откройте project.json.\n\n"
            "Для RVM доступны CPU и CUDA. Опция установщика загрузит официальную модель и проверит SHA-256.\n"
            "Для SAM 3.1 используйте Setup-SAM31.ps1 и доступ к официальным весам или свой файл весов.\n"
            "Для GPU-расчётов требуется драйвер совместимой видеокарты.\n\n"
            "В SHA256SUMS.txt приведены контрольные суммы EXE и BIN.\n",
            encoding="utf-8-sig",
        )
        if release.parent != output or destination.resolve().parent != output:
            raise RuntimeError("Unexpected installer output directory.")
        release.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=Path, default=shutil.which("ISCC"), help="Path to Inno Setup 7 ISCC.exe.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--with-blackwell-gsplat", action="store_true", help="Bundle the compiled gsplat runtime for sm_120.")
    args = parser.parse_args()
    if (sys.platform != "win32" or sys.version_info[:2] != (3, 12)
            or platform.machine().lower() not in {"amd64", "x86_64"}):
        parser.error("Use the Windows x64 Python 3.12 from the full local installation.")
    if args.compiler is None or not args.compiler.is_file():
        parser.error("Provide the Inno Setup 7 compiler with --compiler.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    name = f"{PRODUCT}-Windows-x64"
    destination = output / f"{name}-Installer"
    if destination.exists():
        parser.error(f"The output already exists: {destination}")

    releases = ASSETS | PASS_ASSETS
    assets = {artifact: vendor_asset(RUNTIME / "downloads", artifact, releases) for artifact in releases}
    with TemporaryDirectory(prefix="is-", dir=RUNTIME, ignore_cleanup_errors=True) as folder:
        stage = Path(folder).resolve()
        archive = stage / "payload.zip"
        build(archive, assets, with_passes=True, with_rvm=True,
              with_blackwell_gsplat=args.with_blackwell_gsplat, compression=ZIP_STORED)
        with ZipFile(archive) as payload:
            payload.extractall(stage)
        archive.unlink()

        compile_installer(stage / PRODUCT, args.compiler, destination)
    print(destination, flush=True)


if __name__ == "__main__":
    main()
