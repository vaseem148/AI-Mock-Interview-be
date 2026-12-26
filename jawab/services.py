"""What every part of the application may use."""

import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass, field
from typing import Any

import structlog

from jawab.core.config import Settings
from jawab.core.db import Database
from jawab.core.ratelimit import RateLimiter
from jawab.review.claude import Claude
from jawab.room.gallery import Gallery
from jawab.speech.engine import Engine

log = structlog.get_logger("app")


@dataclass
class Services:
    settings: Settings
    db: Database
    engine: Engine
    claude: Claude
    limiter: RateLimiter
    rooms: set[str] = field(default_factory=set)  # interviews that are taking place now
    gallery: Gallery = field(default_factory=Gallery)  # and who watches them
    _tasks: set[asyncio.Task[Any]] = field(default_factory=set)

    def later(self, work: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """Do something in the background and say so when it fails."""

        async def run() -> Any:
            try:
                return await work
            except Exception:
                log.exception("background_failed")
                return None

        task = asyncio.create_task(run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def finish(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
