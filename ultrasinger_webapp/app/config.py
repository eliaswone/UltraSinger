"""UltraSinger Studio configuration."""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # ultrasinger_webapp/
REPO_DIR = BASE_DIR.parent
ENGINE_DIR = REPO_DIR / "src"
ENGINE_PATH = ENGINE_DIR / "UltraSinger.py"

DATA_DIR = Path(os.environ.get("US_DATA_DIR", str(BASE_DIR / "data"))).resolve()
JOBS_DIR = DATA_DIR / "jobs"
DB_PATH = DATA_DIR / "studio.db"
STATIC_DIR = BASE_DIR / "static"
EXPORT_ROOT = Path(os.environ.get("US_EXPORT_ROOT", Path.home())).expanduser().resolve()

# Interpreter used to run the engine (must have torch/whisperx/demucs).
PYTHON = os.environ.get("US_PYTHON", sys.executable)

WORKERS = max(1, int(os.environ.get("US_WORKERS", "1")))
MAX_UPLOAD_MB = int(os.environ.get("US_MAX_UPLOAD_MB", "500"))
JOB_TIMEOUT_MIN = int(os.environ.get("US_JOB_TIMEOUT_MIN", "120"))
MAX_RSS_ITEMS = int(os.environ.get("US_MAX_RSS_ITEMS", "50"))
MIN_FREE_GB = float(os.environ.get("US_MIN_FREE_GB", "2"))

HOST = os.environ.get("US_HOST", "127.0.0.1")
PORT = int(os.environ.get("US_PORT", "8000"))

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma"}
VIDEO_EXT = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
ALLOWED_EXT = AUDIO_EXT | VIDEO_EXT

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v1", "large-v2", "large-v3"]
DEMUCS_MODELS = [
    "htdemucs",
    "htdemucs_ft",
    "htdemucs_6s",
    "hdemucs_mmi",
    "mdx",
    "mdx_extra",
    "mdx_q",
    "mdx_extra_q",
]
METADATA_SOURCES = ["tags", "musicbrainz", "auto"]


def _find_ffmpeg() -> str | None:
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return str(Path(found).parent)
    candidate = Path.home() / ".hermes/tools/ffmpeg-9.0.1-linux-x64/bin"
    if (candidate / "ffmpeg").exists():
        return str(candidate)
    return None


FFMPEG_DIR = _find_ffmpeg()


def ensure_dirs() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)


def free_gb(path: Path = DATA_DIR) -> float:
    import shutil

    try:
        return shutil.disk_usage(path).free / (1024**3)
    except OSError:
        return 0.0
