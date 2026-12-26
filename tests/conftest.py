"""One PostgreSQL server for the whole run, and empty tables for every test that uses it."""

import asyncio
import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fakes import FakeEngine
from fastapi import FastAPI

from jawab.core.config import Settings
from jawab.main import create_app
from jawab.services import Services

WEB = "http://localhost:3022"


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    given = os.environ.get("TEST_DATABASE_URL")
    if given:
        yield given
        return
    from pgserver.postgres_server import get_server

    folder = Path(tempfile.mkdtemp(prefix="jawab-test-"))
    server = get_server(folder, cleanup_mode="delete")
    try:
        yield server.get_uri("postgres")
    finally:
        server.cleanup()
        shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture(scope="session")
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture(scope="session")
async def app(database_url: str, engine: FakeEngine) -> AsyncIterator[FastAPI]:
    settings = Settings(
        env="test", database_url=database_url, rate_limit_enabled=False, argon2_memory_kib=64, argon2_time_cost=1,
        ai="off", log_level="CRITICAL", rooms=2, _env_file=None,
    )  # fmt: skip
    application = create_app(settings, engine=engine)
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture(scope="session")
async def address(app: FastAPI) -> AsyncIterator[str]:
    """The same application on a real port, for the WebSocket."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, lifespan="off", log_level="critical"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"ws://127.0.0.1:{port}"
    server.should_exit = True
    await task


@pytest.fixture
def services(app: FastAPI) -> Services:
    found: Services = app.state.services
    return found


@pytest.fixture(autouse=True)
async def empty(request: pytest.FixtureRequest) -> None:
    if "app" in request.fixturenames:
        services: Services = request.getfixturevalue("services")
        await services.db.execute("TRUNCATE person RESTART IDENTITY CASCADE")
        engine = request.getfixturevalue("engine")
        engine.true.clear()
        engine.spoken.clear()


class Browser(httpx.AsyncClient):
    async def ok(self, method: str, path: str, **more: Any) -> Any:
        response = await self.request(method, f"/api/{path}", **more)
        assert response.status_code < 400, f"{method} {path}: {response.status_code} {response.text}"
        return response.json() if response.content else None

    async def code(self, method: str, path: str, **more: Any) -> int:
        return (await self.request(method, f"/api/{path}", **more)).status_code


def browser(app: FastAPI, origin: str | None = WEB) -> Browser:
    headers = {"origin": origin} if origin else {}
    return Browser(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers, timeout=30)


@pytest.fixture
async def guest(app: FastAPI) -> AsyncIterator[Browser]:
    async with browser(app) as b:
        await b.ok("POST", "guest")
        yield b


@pytest.fixture
async def stranger(app: FastAPI) -> AsyncIterator[Browser]:
    async with browser(app) as b:
        await b.ok("POST", "guest")
        yield b
