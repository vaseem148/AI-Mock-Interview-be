"""The connection pool and the migrations.

Jawab talks to PostgreSQL in plain SQL. Every table that belongs to somebody has a `person_id`, and every
query filters by it.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import asyncpg
import structlog

from jawab.core.config import ROOT, Settings

log = structlog.get_logger("db")

MIGRATIONS = ROOT / "migrations"
MIGRATION_LOCK = 7_262_302  # any fixed number: two instances must not migrate at the same time

Row = asyncpg.Record
Conn = Any  # asyncpg.Connection or the proxy that a pool hands out: the same methods


def normalize_database_url(url: str) -> str:
    """Accept what Neon, Render and Supabase print. asyncpg does not know `channel_binding`."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if k != "channel_binding"]
    return urlunsplit(("postgresql", parts.netloc, parts.path, urlencode(query), ""))


def resolve_database_url(settings: Settings) -> str:
    if settings.database_url:
        return normalize_database_url(settings.database_url)
    from jawab.core.embedded_pg import embedded_database_url

    return embedded_database_url(settings.embedded_pg_dir)


async def migrate(url: str, directory: Path = MIGRATIONS) -> list[str]:
    """Run the SQL files that this database has not seen yet, each in its own transaction."""
    conn = await asyncpg.connect(url)
    done: list[str] = []
    try:
        await conn.execute("SELECT pg_advisory_lock($1)", MIGRATION_LOCK)
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migration "
            "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        known = {r["name"] for r in await conn.fetch("SELECT name FROM schema_migration")}
        for file in sorted(directory.glob("*.sql")):  # noqa: ASYNC240 - once, before anybody is served
            if file.name in known:
                continue
            async with conn.transaction():
                await conn.execute(await asyncio.to_thread(file.read_text, encoding="utf-8"))
                await conn.execute("INSERT INTO schema_migration (name) VALUES ($1)", file.name)
            done.append(file.name)
            log.info("migrated", file=file.name)
    finally:
        await conn.close()
    return done


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


async def _prepare_connection(conn: Any) -> None:
    await conn.set_type_codec("jsonb", encoder=_dumps, decoder=json.loads, schema="pg_catalog")


class Database:
    """One pool per application (the tests run several applications side by side)."""

    def __init__(self, url: str, size: int = 12) -> None:
        self.url = url
        self.size = size
        self._pool: Any = None

    async def open(self) -> None:
        self._pool = await asyncpg.create_pool(
            self.url,
            min_size=1,
            max_size=self.size,
            max_inactive_connection_lifetime=300,
            command_timeout=60,
            init=_prepare_connection,
        )

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[Conn]:
        async with self._pool.acquire() as conn:
            yield conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Conn]:
        async with self._pool.acquire() as conn, conn.transaction():
            yield conn

    async def fetch(self, sql: str, *args: Any) -> list[Row]:
        rows: list[Row] = await self._pool.fetch(sql, *args)
        return rows

    async def fetchrow(self, sql: str, *args: Any) -> Row | None:
        row: Row | None = await self._pool.fetchrow(sql, *args)
        return row

    async def fetchval(self, sql: str, *args: Any) -> Any:
        return await self._pool.fetchval(sql, *args)

    async def execute(self, sql: str, *args: Any) -> str:
        return str(await self._pool.execute(sql, *args))
