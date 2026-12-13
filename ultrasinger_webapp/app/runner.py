"""Spawn UltraSinger as a subprocess, stream its log and estimate progress."""

import asyncio
import json
import os
import re
import signal
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from . import config, storage
from .models import JobOptions

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Ordered: first match wins when progressing forward.
STAGES: list[tuple[str, re.Pattern, int]] = [
    ("downloading", re.compile(r"Downloading (from YouTube|Video with Audio)"), 2),
    ("preparing", re.compile(r"Creating output folder"), 5),
    ("separating", re.compile(r"Separating vocals|reusing cached separated vocals"), 12),
    ("analyzing", re.compile(r"BPM is|Detecting musical key"), 35),
    (
        "transcribing",
        re.compile(
            r"Transcribing |reusing cached transcribed data|LRCLIB|"
            r"Using lyrics from file|Aligning original lyrics|reusing cached aligned lyrics"
        ),
        42,
    ),
    ("pitching", re.compile(r"Using (CREPE|swiftf0)|Pitching with|reusing cached pitch data"), 68),
    ("writing", re.compile(r"Creating midi_segments|Creating midi file"), 88),
    ("writing", re.compile(r"Creating UltraStar file"), 96),
]

TITLE_RE = re.compile(r"Using embedded file tags: Artist=(.*?) Title=(.*)$")
ORIGIN_RE = re.compile(r"Lyrics origin: (whisper|(?:whisper\+)?(?:lrclib|lyrics\.ovh|embedded|file))")
RESULT_TXT = "*.txt"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean(line: str) -> str:
    return ANSI_RE.sub("", line).rstrip("\r\n")


class Runner:
    def __init__(self, store, hub):
        self.store = store
        self.hub = hub
        self.procs: dict[str, asyncio.subprocess.Process] = {}
        self._cancel: set[str] = set()

    async def run(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if not job or job["status"] != "pending":
            return

        job_dir = storage.job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = storage.output_dir(job_id)
        log_file = storage.log_path(job_id)

        # A destination can disappear or change while queued. Validate it again
        # at export, without making the conversion itself depend on it.
        options = dict(job.get("options") or {})
        folder = options.pop("output_folder", None)
        opts = JobOptions(**options)
        self.store.update(
            job_id, status="processing", stage="starting", progress=1, started_at=now(), error=None
        )
        await self._publish(job_id)
        stdin_arg, input_path, pre_error = await self._prepare_input(job)
        if job_id in self._cancel:
            await self._cancelled(job_id)
            return

        if pre_error:
            self._fail(job_id, pre_error)
            await self._publish(job_id)
            return

        cmd = [
            config.PYTHON,
            "-u",
            str(config.ENGINE_PATH),
            "-i",
            stdin_arg,
            "-o",
            str(out_dir),
            *opts.to_argv(),
        ]
        if opts.lyrics_source == "file":
            cmd += ["--lyrics_file", str(storage.lyrics_file(job_id))]

        env = os.environ.copy()
        if config.FFMPEG_DIR:
            env["PATH"] = config.FFMPEG_DIR + os.pathsep + env.get("PATH", "")
        env.update(
            {
                "PYTHONUNBUFFERED": "1",
                "PYTHONIOENCODING": "utf-8",
                "TERM": "dumb",
                "NO_COLOR": "1",
            }
        )

        with log_file.open("a", encoding="utf-8", errors="replace") as log:
            log.write(f"$ {' '.join(cmd)}\n")
            log.flush()
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(config.ENGINE_DIR),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                    env=env,
                )
            except OSError as exc:
                self._fail(job_id, f"Could not start the engine: {exc}")
                await self._publish(job_id)
                return

            self.procs[job_id] = proc
            if job_id in self._cancel:
                await self._kill(proc)
            self.store.update(job_id, pid=proc.pid)
            stage_idx = -1
            progress = 1

            async def pump() -> int:
                nonlocal stage_idx, progress
                buffer = b""
                assert proc.stdout is not None
                while True:
                    chunk = await proc.stdout.read(4096)
                    parts = re.split(rb"[\r\n]+", buffer + chunk)
                    buffer = parts.pop() if chunk else b""
                    for raw in parts:
                        line = _clean(raw.decode("utf-8", errors="replace"))
                        if not line:
                            continue
                        log.write(line + "\n")
                        log.flush()
                        origin = ORIGIN_RE.fullmatch(line)
                        if origin:
                            self.store.update(job_id, report={"lyrics_origin": origin[1]})
                            await self._publish(job_id)
                            continue
                        m = TITLE_RE.search(line)
                        changed = bool(m)
                        if m:
                            title = f"{m.group(1).strip()} - {m.group(2).strip()}"
                            self.store.update(job_id, title=title)
                        for idx, (stage, pattern, pct) in enumerate(STAGES):
                            if idx > stage_idx and pattern.search(line):
                                stage_idx = idx
                                progress = max(progress, pct)
                                self.store.update(job_id, stage=stage, progress=progress)
                                changed = True
                                break
                        if changed:
                            await self._publish(job_id)
                    if not chunk:
                        return await proc.wait()

            try:
                rc = await asyncio.wait_for(pump(), timeout=config.JOB_TIMEOUT_MIN * 60)
            except (asyncio.TimeoutError, TimeoutError):
                await self._kill(proc)
                self._fail(job_id, f"Job exceeded {config.JOB_TIMEOUT_MIN} minutes")
                await self._publish(job_id)
                return
            except asyncio.CancelledError:
                await self._kill(proc)
                raise
            finally:
                self.procs.pop(job_id, None)

        if job_id in self._cancel:
            await self._cancelled(job_id)
            return

        result_dir = storage.find_result_dir(job_id)
        if rc == 0 and result_dir is not None:
            zip_path = await asyncio.to_thread(storage.make_zip, job_id, result_dir)
            if job_id in self._cancel:
                await self._cancelled(job_id)
                return
            report = {}
            if folder:
                try:
                    exported = await asyncio.to_thread(
                        storage.export_song, folder, zip_path, result_dir.name, lambda: job_id in self._cancel
                    )
                    report["output_path"] = str(exported)
                except (OSError, ValueError):
                    if job_id in self._cancel:
                        await self._cancelled(job_id)
                        return
                    report["export_error"] = True
                self._cancel.discard(job_id)
            self.store.update(
                job_id,
                report=report,
                status="completed",
                stage="done",
                progress=100,
                result_path=str(zip_path),
                result_name=f"{result_dir.name}.zip",
                finished_at=now(),
            )
        else:
            tail = self._log_tail(log_file)
            reason = (
                "The engine finished without producing an UltraStar file"
                if rc == 0
                else f"Engine exited with code {rc}"
            )
            self.store.update(job_id, status="failed", error=f"{reason}\n{tail}", finished_at=now())
        await self._publish(job_id)

    async def _cancelled(self, job_id: str) -> None:
        self._cancel.discard(job_id)
        self.store.update(job_id, status="cancelled", finished_at=now())
        await self._publish(job_id)

    async def cancel(self, job_id: str) -> None:
        self._cancel.add(job_id)
        proc = self.procs.get(job_id)
        if proc and proc.returncode is None:
            await self._kill(proc)
        else:
            job = self.store.get(job_id)
            if job and job["status"] == "pending":
                await self._cancelled(job_id)

    async def _prepare_input(self, job: dict) -> tuple[str, str | None, str | None]:
        """Return (argument for -i, local input path, error)."""
        source_type = job["source_type"]
        if source_type == "url":
            return job["source"], None, None
        if source_type == "rss":
            from .sources import download_to

            ext = Path(urlsplit(job["source"]).path).suffix.lower()
            dest = storage.input_dir(job["id"]) / (
                "audio" + (ext if ext in config.AUDIO_EXT else ".mp3")
            )
            self.store.update(job["id"], stage="downloading", progress=2)
            await self._publish(job["id"])
            try:
                await download_to(job["source"], dest, max_mb=config.MAX_UPLOAD_MB)
            except Exception as exc:  # noqa: BLE001 - surfaced to the UI
                return "", None, f"Could not download the audio: {exc}"
            return str(dest), str(dest), None
        # uploaded file
        path = job.get("input_path")
        if not path or not Path(path).exists():
            return "", None, "Input file not found"
        return str(path), str(path), None

    @staticmethod
    async def _kill(proc: asyncio.subprocess.Process) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass

    def _fail(self, job_id: str, error: str) -> None:
        self.store.update(job_id, status="failed", error=error, finished_at=now())

    @staticmethod
    def _log_tail(path: Path, lines: int = 15) -> str:
        try:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(content[-lines:])
        except OSError:
            return ""

    async def _publish(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job:
            await self.hub.publish(job)
