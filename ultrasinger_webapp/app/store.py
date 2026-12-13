"""SQLite persistence for jobs. One connection per call, WAL mode."""

import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from . import config

_lock = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    batch_id      TEXT,
    source_type   TEXT NOT NULL,
    source        TEXT NOT NULL,
    title         TEXT NOT NULL,
    status        TEXT NOT NULL,
    stage         TEXT,
    progress      INTEGER NOT NULL DEFAULT 0,
    options_json  TEXT NOT NULL DEFAULT '{}',
    input_path    TEXT,
    error         TEXT,
    result_path   TEXT,
    result_name   TEXT,
    pid           INTEGER,
    created_at    TEXT NOT NULL,
    started_at    TEXT,
    finished_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);
CREATE TABLE IF NOT EXISTS job_reports (
    job_id TEXT PRIMARY KEY,
    report_json TEXT NOT NULL
);
"""
_JOBS = "SELECT jobs.*, report_json FROM jobs LEFT JOIN job_reports ON job_id = jobs.id"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


class JobStore:
    def __init__(self, db_path=None):
        config.ensure_dirs()
        self.db_path = str(db_path or config.DB_PATH)
        with _connect() as conn:
            conn.executescript(_SCHEMA)

    @staticmethod
    def _row(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
        if row is None:
            return None
        job = dict(row)
        job["report"] = json.loads(job.pop("report_json") or "{}")
        try:
            job["options"] = json.loads(job.pop("options_json") or "{}")
        except json.JSONDecodeError:
            job["options"] = {}
        return job

    def create(
        self,
        *,
        source_type: str,
        source: str,
        title: str,
        options: dict | None = None,
        input_path: str | None = None,
        batch_id: str | None = None,
    ) -> dict:
        job_id = uuid.uuid4().hex
        with _lock, _connect() as conn:
            conn.execute(
                """INSERT INTO jobs (id, batch_id, source_type, source, title, status,
                   stage, progress, options_json, input_path, created_at)
                   VALUES (?, ?, ?, ?, ?, 'pending', 'queued', 0, ?, ?, ?)""",
                (
                    job_id,
                    batch_id,
                    source_type,
                    source,
                    title,
                    json.dumps(options or {}),
                    input_path,
                    now(),
                ),
            )
        return self.get(job_id)

    def update(self, job_id: str, *, report=None, **fields) -> Optional[dict]:
        if not fields and not report:
            return self.get(job_id)
        if "options" in fields:
            fields["options_json"] = json.dumps(fields.pop("options"))
        if fields.get("status") in {"failed", "cancelled", "completed"}:
            fields.setdefault("finished_at", now())
        if "progress" in fields and fields["progress"] is not None:
            fields["progress"] = max(0, min(100, int(fields["progress"])))
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [job_id]
        with _lock, _connect() as conn:
            if fields:
                updated = conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", vals)
                if not updated.rowcount:
                    return None
            if report or "stage" in fields or "finished_at" in fields:
                # The terminal snapshot must include its final timings and origin.
                row = conn.execute("SELECT report_json FROM job_reports WHERE job_id = ?", (job_id,)).fetchone()
                details = json.loads(row[0]) if row else {}
                details.update(report or {})
                stage = fields.get("stage")
                if stage in {"starting", "downloading"}:
                    stage = "preparing"
                if stage and stage not in {"queued", "interrupted", "done"}:
                    details.setdefault("starts", {}).setdefault(stage, time.time())
                if fields.get("finished_at") and details.get("starts"):
                    details.setdefault("ended", time.time())
                conn.execute(
                    "INSERT OR REPLACE INTO job_reports VALUES (?, ?)", (job_id, json.dumps(details))
                )
        return self.get(job_id)

    def delete(self, job_id: str) -> None:
        with _lock, _connect() as conn:
            conn.execute("DELETE FROM job_reports WHERE job_id = ?", (job_id,))
            conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def get(self, job_id: str) -> Optional[dict]:
        with _connect() as conn:
            row = conn.execute(_JOBS + " WHERE id = ?", (job_id,)).fetchone()
        return self._row(row)

    def list_jobs(self, status: str | None = None, limit: int = 200) -> list[dict]:
        with _connect() as conn:
            if status:
                rows = conn.execute(
                    _JOBS + " WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    _JOBS + " ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [self._row(r) for r in rows]

    def pending_ids(self) -> list[str]:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE status = 'pending' ORDER BY created_at"
            ).fetchall()
        return [r["id"] for r in rows]

    def processing_ids(self) -> list[str]:
        with _connect() as conn:
            rows = conn.execute("SELECT id FROM jobs WHERE status = 'processing'").fetchall()
        return [r["id"] for r in rows]

    def recover(self) -> tuple[int, int]:
        """Mark orphaned processing jobs failed, return (pending, failed) counts."""
        orphaned = self.processing_ids()
        for jid in orphaned:
            self.update(
                jid,
                status="failed",
                stage="interrupted",
                error="Server restarted while the job was running",
                finished_at=now(),
            )
        return len(self.pending_ids()), len(orphaned)
