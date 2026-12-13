"""FastAPI application factory with lifespan wiring and static UI."""

import contextlib
import logging

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .queue import Hub, JobQueue
from .routes import router
from .runner import Runner
from .runtime import runtime
from .store import JobStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ultrasinger.studio")


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    config.ensure_dirs()
    runtime.store = JobStore()
    runtime.hub = Hub()
    runtime.runner = Runner(runtime.store, runtime.hub)
    runtime.queue = JobQueue(runtime.store, runtime.runner, workers=config.WORKERS)

    pending, orphaned = runtime.store.recover()
    log.info("Recovered store: %s pending re-queued, %s interrupted jobs failed", pending, orphaned)

    await runtime.queue.start()
    log.info("UltraSinger Studio ready on http://%s:%s", config.HOST, config.PORT)

    try:
        yield
    finally:
        await runtime.queue.stop()


def create_app() -> FastAPI:
    app = FastAPI(title="UltraSinger Studio", version="3.0", lifespan=lifespan)

    @app.middleware("http")
    async def simple_cors(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    app.include_router(router)
    app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(str(config.STATIC_DIR / "index.html"))

    return app


app = create_app()
