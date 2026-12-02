"""Local camera matchmove and Gaussian splatting for video shots."""

from pathlib import Path

__version__ = "2.4.2"
GUIDE_VERSION = __version__
APP_NAME = "AR:S_Track"
APP_AUTHOR = "_flatline_"
APP_ICON = Path(__file__).with_name("assets") / "ars-track.ico"


def guide_path(language: str) -> Path:
    edition = "EN" if language == "en" else "RU"
    return Path(__file__).resolve().parents[1] / "output" / "pdf" / f"ARS_Track_{GUIDE_VERSION}_User_Guide_{edition}.pdf"
