"""In-process pub/sub hub and the single-worker job queue."""

import asyncio
import contextlib
import json


class Hub:
    """Fan-out of job updates to every connected SSE client."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue] = set()

    @contextlib.asynccontextmanager
    async def subscribe(self):
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        try:
            yield q
        finally:
            self._subscribers.discard(q)

    async def publish(self, job: dict) -> None:
        payload = json.dumps({"type": "job", "job": job}, default=str)
        for q in list(self._subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass


class JobQueue:
    """Feeds job ids to N workers. N=1 by default: the pipeline saturates the GPU."""

    def __init__(self, store, runner, workers: int = 1):
        self.store = store
        self.runner = runner
        self.workers = workers
        self.q: asyncio.Queue[str] = asyncio.Queue()
        self.tasks: list[asyncio.Task] = []
        self._running: set[str] = set()

    async def start(self) -> None:
        self.tasks = [asyncio.create_task(self._worker(i)) for i in range(self.workers)]
        for job_id in self.store.pending_ids():
            self.q.put_nowait(job_id)

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def enqueue(self, job_id: str) -> None:
        await self.runner.hub.publish(self.store.get(job_id))
        await self.q.put(job_id)

    def position(self, job_id: str) -> int | None:
        if job_id in self._running:
            return 0
        # asyncio.Queue has no peek; rebuild the list from the private deque
        ids = list(getattr(self.q, "_queue", ()))  # noqa: SLF001 - internal deque
        return ids.index(job_id) + 1 if job_id in ids else None

    async def _worker(self, index: int) -> None:
        while True:
            job_id = await self.q.get()
            try:
                job = self.store.get(job_id)
                if not job or job["status"] != "pending":
                    continue
                self._running.add(job_id)
                await self.runner.run(job_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep the worker alive
                self.store.update(job_id, status="failed", error=f"Unexpected error: {exc}")
                job = self.store.get(job_id)
                if job:
                    await self.runner.hub.publish(job)
            finally:
                self._running.discard(job_id)
                self.q.task_done()
