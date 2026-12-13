"""HTTP API for UltraSinger Studio."""

import asyncio
import json
import shutil
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse

from . import config, sources, storage
from .models import JobOptions, RssJobRequest, RssPreviewRequest, UrlRequest
from .runtime import runtime

router = APIRouter(prefix="/api")


@lru_cache(maxsize=1)
def _gpu_info() -> dict:
    """Detect CUDA without importing torch: keeps ~2 GB out of the web process."""
    import shutil
    import subprocess

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                return {"gpu": "cuda", "device": out.stdout.strip().splitlines()[0]}
        except Exception:  # noqa: BLE001
            pass
    return {"gpu": "cpu", "device": None}


@router.get("/system")
async def system():
    free = config.free_gb()
    info = _gpu_info()
    return {
        "gpu": info["gpu"],
        "device": info["device"],
        "ffmpeg_ok": config.FFMPEG_DIR is not None,
        "ffmpeg_dir": config.FFMPEG_DIR,
        "workers": config.WORKERS,
        "queue_len": runtime.queue.q.qsize() if runtime.queue else 0,
        "whisper_models": config.WHISPER_MODELS,
        "demucs_models": config.DEMUCS_MODELS,
        "metadata_sources": config.METADATA_SOURCES,
        "disk_free_gb": round(free, 1),
        "min_free_gb": config.MIN_FREE_GB,
        "engine_path": str(config.ENGINE_PATH),
        "export_root": str(config.EXPORT_ROOT),
    }


@router.get("/jobs")
async def list_jobs(status: Optional[str] = None, limit: int = 100):
    return runtime.store.list_jobs(status=status, limit=limit)


@router.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = runtime.store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    job["queue_position"] = runtime.queue.position(job_id)
    return job


@router.get("/jobs/{job_id}/log", response_class=PlainTextResponse)
async def get_log(job_id: str):
    if not runtime.store.get(job_id):
        raise HTTPException(404, "Job not found")
    path = storage.log_path(job_id)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


@router.post("/jobs", status_code=201)
async def create_jobs(
    files: list[UploadFile] = File(...),
    options: str = Form("{}"),
    lyrics: UploadFile | None = File(None),
):
    try:
        opts = JobOptions(**json.loads(options or "{}"))
    except Exception as exc:  # noqa: BLE001 - pydantic/JSON validation
        raise HTTPException(422, f"Invalid options: {exc}") from exc

    if config.free_gb() < config.MIN_FREE_GB:
        raise HTTPException(507, f"Not enough disk space (min {config.MIN_FREE_GB} GB)")

    words = None
    if opts.lyrics_source == "file":
        if (
            not lyrics
            or len(files) != 1
            or Path(lyrics.filename or "").suffix.lower() not in {".lrc", ".txt"}
        ):
            raise HTTPException(422, "Select one song and one TXT or LRC file")
        words = await lyrics.read(1024 * 1024 + 1)
        if len(words) > 1024 * 1024 or not words.strip():
            raise HTTPException(422, "Expected a non-empty lyrics file up to 1 MiB")
        try:
            words.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(422, "Save the lyrics as UTF-8") from exc

    batch_id = uuid.uuid4().hex
    created = []
    for upload in files:
        name = Path((upload.filename or "audio").replace("\\", "/")).name
        ext = Path(name).suffix.lower()
        if ext not in config.ALLOWED_EXT:
            raise HTTPException(415, f"Unsupported file type: {ext or 'unknown'}")
        if upload.size is not None and upload.size > config.MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"{name} exceeds {config.MAX_UPLOAD_MB} MB")

    for upload in files:
        name = Path(upload.filename.replace("\\", "/")).name
        job = runtime.store.create(
            source_type="file",
            source=name,
            title=Path(name).stem,
            options=opts.model_dump(exclude_none=True),
            batch_id=batch_id,
        )
        dest = storage.input_dir(job["id"]) / name

        size = 0
        try:
            if words is not None:
                suffix = Path(lyrics.filename).suffix.lower()
                (storage.job_dir(job["id"]) / ("lyrics" + suffix)).write_bytes(words)
            with dest.open("wb") as fh:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > config.MAX_UPLOAD_MB * 1024 * 1024:
                        raise HTTPException(413, f"{name} exceeds {config.MAX_UPLOAD_MB} MB")
                    fh.write(chunk)
        except (OSError, HTTPException, asyncio.CancelledError):
            storage.delete_job(job["id"])
            runtime.store.delete(job["id"])
            raise
        finally:
            await upload.close()

        runtime.store.update(job["id"], input_path=str(dest))
        await runtime.queue.enqueue(job["id"])
        created.append(runtime.store.get(job["id"]))

    return {"batch_id": batch_id, "jobs": created}


@router.post("/jobs/urls", status_code=201)
async def create_url_jobs(req: UrlRequest):
    opts = req.options or JobOptions()
    if opts.lyrics_source == "file":
        raise HTTPException(422, "Custom lyrics require a file upload")
    if not req.urls:
        raise HTTPException(422, "No URLs provided")
    batch_id = uuid.uuid4().hex
    created = []
    if len(req.urls) > 50:
        raise HTTPException(422, "Send up to 50 links per batch")
    try:
        urls = await asyncio.to_thread(lambda: [sources.validate_url(raw) for raw in req.urls])
    except sources.SourceError as exc:
        raise HTTPException(422, str(exc)) from exc
    for url in urls:
        job = runtime.store.create(
            source_type="url",
            source=url,
            title=url,
            options=opts.model_dump(exclude_none=True),
            batch_id=batch_id,
        )
        await runtime.queue.enqueue(job["id"])
        created.append(runtime.store.get(job["id"]))
    return {"batch_id": batch_id, "jobs": created}


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    job = runtime.store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] not in {"pending", "processing"}:
        raise HTTPException(409, f"Job is {job['status']}")
    await runtime.runner.cancel(job_id)
    return {"ok": True}


@router.post("/jobs/{job_id}/retry", status_code=201)
async def retry_job(job_id: str):
    job = runtime.store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] not in {"failed", "cancelled"}:
        raise HTTPException(409, "Only failed or cancelled jobs can be retried")
    if job["source_type"] == "file" and not (
        job["input_path"] and Path(job["input_path"]).exists()
    ):
        raise HTTPException(409, "The uploaded file is no longer available")
    new_job = runtime.store.create(
        source_type=job["source_type"],
        source=job["source"],
        title=job["title"],
        options=job["options"],
        input_path=job["input_path"],
        batch_id=job["batch_id"],
    )
    if job["source_type"] == "file":
        src = Path(job["input_path"])
        dest = storage.input_dir(new_job["id"]) / src.name
        try:
            await asyncio.to_thread(shutil.copyfile, src, dest)
            if job["options"].get("lyrics_source") == "file":
                words = storage.lyrics_file(job_id)
                shutil.copyfile(words, storage.job_dir(new_job["id"]) / words.name)
        except OSError as exc:
            storage.delete_job(new_job["id"])
            runtime.store.delete(new_job["id"])
            raise HTTPException(409, "Could not copy the song and lyrics") from exc
        new_job = runtime.store.update(new_job["id"], input_path=str(dest))
    await runtime.queue.enqueue(new_job["id"])
    return new_job


@router.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    job = runtime.store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] in {"pending", "processing"}:
        await runtime.runner.cancel(job_id)
    storage.delete_job(job_id)
    runtime.store.delete(job_id)
    return {"ok": True}


@router.get("/jobs/{job_id}/download")
async def download_job(job_id: str):
    job = runtime.store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] != "completed" or not job.get("result_path"):
        raise HTTPException(409, "Job is not completed")
    path = Path(job["result_path"])
    if not path.exists():
        raise HTTPException(410, "Result file was removed")
    return FileResponse(
        path, media_type="application/zip", filename=job.get("result_name") or f"{job_id}.zip"
    )


@router.get("/jobs/{job_id}/files")
async def list_result_files(job_id: str):
    job = runtime.store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    result_dir = storage.find_result_dir(job_id)
    if not result_dir:
        raise HTTPException(409, "No result available")
    files = []
    for p in sorted(result_dir.rglob("*")):
        if p.is_file() and "cache" not in p.relative_to(result_dir).parts:
            files.append(
                {
                    "name": str(p.relative_to(result_dir)),
                    "size": p.stat().st_size,
                    "url": f"/api/jobs/{job_id}/files/{quote(str(p.relative_to(result_dir)))}",
                }
            )
    return {"root": result_dir.name, "files": files}


@router.get("/jobs/{job_id}/files/{path:path}")
async def get_result_file(job_id: str, path: str):
    job = runtime.store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    result_dir = storage.find_result_dir(job_id)
    if not result_dir:
        raise HTTPException(409, "No result available")
    target = (result_dir / path).resolve()
    if not target.is_relative_to(result_dir.resolve()) or not target.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(target, filename=target.name)


def _previews(job_id: str):
    job = runtime.store.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return storage.preview_files(job)


@router.get("/jobs/{job_id}/preview")
def previews(job_id: str):
    manifest = {}
    for key, path in _previews(job_id).items():
        # A browser must not continue a byte range from Demucs WAV into the final encode.
        version = "temp" if "cache" in path.relative_to(storage.job_dir(job_id)).parts else "final"
        manifest[key] = f"/api/jobs/{job_id}/preview/{key}?v={version}"
    return manifest


@router.get("/jobs/{job_id}/preview/{kind}")
def preview(job_id: str, kind: str):
    path = _previews(job_id).get(kind)
    if not path:
        raise HTTPException(404, "Preview not available")
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@router.post("/rss/preview")
async def rss_preview(req: RssPreviewRequest):
    try:
        return await asyncio.to_thread(sources.parse_feed, req.url)
    except sources.SourceError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/rss/upload")
async def rss_upload(file: UploadFile = File(...)):
    name = file.filename or "feed.xml"
    if not name.lower().endswith((".xml", ".rss", ".atom")):
        raise HTTPException(415, "Expected an .xml/.rss/.atom file")
    try:
        data = await file.read(sources.MAX_FEED + 1)
        return await asyncio.to_thread(sources.parse_contents, data)
    except sources.SourceError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/jobs/rss", status_code=201)
async def create_rss_jobs(req: RssJobRequest):
    opts = req.options or JobOptions()
    if opts.lyrics_source == "file":
        raise HTTPException(422, "Custom lyrics require a file upload")
    if not 1 <= len(req.items) <= config.MAX_RSS_ITEMS:
        raise HTTPException(422, f"Select between 1 and {config.MAX_RSS_ITEMS} episodes")
    try:
        urls = await asyncio.to_thread(
            lambda: [sources.validate_url(item.audio_url, allow_http=True) for item in req.items]
        )
    except sources.SourceError as exc:
        raise HTTPException(400, str(exc)) from exc
    batch_id = uuid.uuid4().hex
    created = []
    for item, url in zip(req.items, urls):
        job = runtime.store.create(
            source_type="rss",
            source=url,
            title=item.title,
            options=opts.model_dump(exclude_none=True),
            batch_id=batch_id,
        )
        await runtime.queue.enqueue(job["id"])
        created.append(runtime.store.get(job["id"]))
    return {"batch_id": batch_id, "jobs": created}


@router.get("/events")
async def events():
    async def gen():
        async with runtime.hub.subscribe() as q:
            snapshot = runtime.store.list_jobs(limit=50)
            for job in snapshot:
                yield f"data: {json.dumps({'type': 'job', 'job': job}, default=str)}\n\n"
            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=15)
                    yield f"data: {payload}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
