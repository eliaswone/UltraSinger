"""Per-job directories, result discovery, zip creation and cleanup."""

import shutil
import zipfile
from pathlib import Path

from . import config


def job_dir(job_id: str) -> Path:
    return config.JOBS_DIR / job_id


def input_dir(job_id: str) -> Path:
    p = job_dir(job_id) / "input"
    p.mkdir(parents=True, exist_ok=True)
    return p


def lyrics_file(job_id: str) -> Path:
    # UltraSinger chooses timestamp parsing by extension.
    lrc = job_dir(job_id) / "lyrics.lrc"
    return lrc if lrc.is_file() else lrc.with_suffix(".txt")


def output_dir(job_id: str) -> Path:
    p = job_dir(job_id) / "output"
    p.mkdir(parents=True, exist_ok=True)
    return p


def log_path(job_id: str) -> Path:
    job_dir(job_id).mkdir(parents=True, exist_ok=True)
    return job_dir(job_id) / "log.txt"


def find_result_dir(job_id: str) -> Path | None:
    """The engine creates <out>/<Artist - Title>/. Return the folder with a .txt."""
    root = output_dir(job_id)
    for sub in root.iterdir():
        if sub.is_dir() and sub.name != "cache":
            if any(sub.glob("*.txt")):
                return sub
    # fallback: .txt directly under output/
    if any(root.glob("*.txt")):
        return root
    return None


def make_zip(job_id: str, result_dir: Path) -> Path:
    zip_path = job_dir(job_id) / "result.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(result_dir.rglob("*")):
            if (
                item.is_file()
                and "cache" not in item.relative_to(result_dir).parts
                and item.resolve().is_relative_to(result_dir.resolve())
            ):
                arcname = Path(result_dir.name) / item.relative_to(result_dir)
                # audio is already compressed: store it as-is
                if item.suffix.lower() in {".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac"}:
                    zf.write(item, arcname, compress_type=zipfile.ZIP_STORED)
                else:
                    zf.write(item, arcname, compress_type=zipfile.ZIP_DEFLATED)
    return zip_path


def preview_files(job: dict) -> dict[str, Path]:
    """Expose stable track names, never a path supplied by a browser."""
    root = job_dir(job["id"])
    tracks = {}
    if job["input_path"]:
        tracks["original"] = Path(job["input_path"])
    output = root / "output"
    if job["status"] == "completed":
        folder = find_result_dir(job["id"])
        if folder:
            for path in sorted(folder.iterdir()):
                stem = path.stem.casefold()
                if path.suffix.lower() == ".txt":
                    tracks["chart"] = path
                elif path.suffix.lower() in config.AUDIO_EXT:
                    if stem.endswith("[vocals]"):
                        tracks["vocals"] = path
                    elif stem.endswith(("[instrumental]", "[karaoke]")):
                        tracks["instrumental"] = path
                    else:
                        tracks["original"] = path
    elif job["stage"] in {"analyzing", "transcribing", "pitching", "writing"}:
        # Demucs closes both WAV files before the engine reports BPM.
        for voice in output.glob("**/cache/separated/*/*/vocals.wav"):
            tracks["vocals"] = voice
            tracks["instrumental"] = voice.with_name("no_vocals.wav")
            break
    return {
        key: path
        for key, path in tracks.items()
        if path.resolve().is_relative_to(root.resolve()) and path.is_file()
    }


def delete_job(job_id: str) -> None:
    shutil.rmtree(job_dir(job_id), ignore_errors=True)
