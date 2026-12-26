"""The application: puts the parts together and takes them apart again.

The port opens before the models are loaded, and /api/health says how far they are.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import structlog
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, Response

from jawab.core.config import Settings, get_settings
from jawab.core.db import Database, migrate, resolve_database_url
from jawab.core.errors import AppError, error_body, install_error_handlers
from jawab.core.logging import RequestLog, configure_logging
from jawab.core.ratelimit import RateLimiter
from jawab.review.claude import Claude
from jawab.room.voicebox import VoiceBox
from jawab.routes import groups, material, people, practice, room
from jawab.routes.deps import check_origin
from jawab.services import Services
from jawab.speech.engine import Engine, LocalEngine

log = structlog.get_logger("app")

DESCRIPTION = """
Jawab holds job interviews by voice, listens to how something is said and what is missing, and lets people
answer the weak ones again.

* The conversation itself runs over a WebSocket at `/api/room`; `POST /api/interviews/{id}/ticket` opens it.
* Whoever has invited a group watches it over a second one at `/api/watch`; `POST /api/groups/{id}/ticket` opens it.
* Everything else needs the cookie that `POST /api/guest` or `POST /api/sign-in` sets.
* Errors always look like `{"error": {"code", "message", "details"}}`.
"""


async def tidy_up(services: Services) -> None:
    """Every hour: forget guests whose time is over, with everything that belongs to them."""
    while True:
        gone = await services.db.execute("DELETE FROM person WHERE expires_at < now()")
        await services.db.execute("DELETE FROM session WHERE expires_at < now()")
        await services.db.execute("DELETE FROM share WHERE expires_at < now()")
        if not gone.endswith(" 0"):
            log.info("guests_forgotten", count=gone.split()[-1])
        await asyncio.sleep(3600)


def create_app(
    settings: Settings | None = None, *, engine: Engine | None = None, claude: Claude | None = None
) -> FastAPI:
    """The tests bring an engine that hears what they tell it to, and a stand-in for Claude."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, json=settings.json_logs)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        url = await asyncio.to_thread(resolve_database_url, settings)
        await migrate(url)
        db = Database(url, settings.db_pool_size)
        await db.open()
        ears = engine or LocalEngine(settings.models_dir, settings.threads)
        services = Services(
            settings, db, ears, claude or Claude(settings), RateLimiter(enabled=settings.rate_limit_enabled)
        )
        app.state.services = services
        app.state.voice_box = VoiceBox(ears, None if engine else Path(settings.models_dir) / "spoken")
        services.later(ears.prepare())
        services.later(tidy_up(services))
        if engine is None:
            services.later(app.state.voice_box.warm_up())
        log.info("started", env=settings.env, claude=services.claude.on)
        try:
            yield
        finally:
            await services.finish()
            await services.claude.close()
            if isinstance(ears, LocalEngine):
                ears.close()
            await db.close()

    app = FastAPI(
        title="Jawab API", version=settings.app_version, description=DESCRIPTION,
        docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json", lifespan=lifespan,
    )  # fmt: skip
    install_error_handlers(app)

    @app.middleware("http")
    async def guard(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            try:
                check_origin(request, settings)
            except AppError as exc:
                return JSONResponse(error_body(exc.code, exc.message), exc.status)
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response

    app.add_middleware(RequestLog)

    api = APIRouter(prefix="/api")
    for part in (people, practice, material, groups, room):
        api.include_router(part.router)

    @api.get("/health", tags=["operations"])
    async def health() -> JSONResponse:
        services: Services = app.state.services
        body: dict[str, Any] = {"status": "ok", "version": settings.app_version}
        try:
            await services.db.fetchval("SELECT 1")
            body["database"] = "ok"
        except Exception as exc:  # noqa: BLE001 - any reason means that we are down
            return JSONResponse(body | {"status": "down", "database": type(exc).__name__}, 503)
        body |= {
            "models": getattr(services.engine, "state", "ready"),
            "claude": services.claude.on,
            "rooms": len(services.rooms),
        }
        return JSONResponse(body)

    app.include_router(api)
    return app
