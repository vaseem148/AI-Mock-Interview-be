"""Two doors, both WebSockets: the room of a candidate, and the place from which a group is watched.

Sound goes in and comes out as binary messages, the rest is JSON.
"""

import asyncio
import json
from typing import Any
from uuid import UUID

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from jawab.core.errors import AppError
from jawab.core.security import token_hash
from jawab.room.director import Left, Room
from jawab.room.gallery import CANDIDATE, Asked, Inside, Watcher
from jawab.services import Services
from jawab.speech.sound import from_pcm
from jawab.speech.turns import RATE

router = APIRouter()
log = structlog.get_logger("room")

MAX_MESSAGE = 64_000  # two seconds of sound
MAX_QUESTION = 40 * RATE * 2  # forty seconds


def dumps(message: dict[str, Any]) -> str:
    return json.dumps(message, ensure_ascii=False, separators=(",", ":"))


def loads(text: str) -> dict[str, Any]:
    try:
        told = json.loads(text)
    except ValueError:
        return {}
    return told if isinstance(told, dict) else {}


async def welcome(socket: WebSocket, services: Services) -> bool:
    """A browser says from which website it comes. Others are turned away before the door opens."""
    origin = socket.headers.get("origin")
    if origin is not None and origin.rstrip("/") not in services.settings.allowed_origins:
        await socket.close(4403)
        return False
    return True


@router.websocket("/room")
async def room(socket: WebSocket, ticket: str = "") -> None:
    services: Services = socket.app.state.services
    if not await welcome(socket, services):
        return
    row = await services.db.fetchrow(
        """WITH used AS (DELETE FROM ticket WHERE token_hash = $1 AND interview_id IS NOT NULL RETURNING interview_id, expires_at)
           SELECT i.* FROM used u JOIN interview i ON i.id = u.interview_id WHERE u.expires_at > now() AND i.status <> 'done'""",
        token_hash(ticket),
    )
    await socket.accept()
    if row is None:
        await socket.close(4401)
        return
    if not services.engine.ready:
        await socket.close(4503)
        return
    name = str(row["id"])
    if name in services.rooms or len(services.rooms) >= services.settings.rooms:
        await socket.close(4409 if name in services.rooms else 4429)
        return
    services.rooms.add(name)
    lock = asyncio.Lock()  # a line and its sound stay together

    async def send(message: dict[str, Any]) -> None:
        async with lock:
            await socket.send_text(dumps(message))

    async def send_sound(data: bytes) -> None:
        async with lock:
            await socket.send_bytes(data)

    seat = services.gallery.sit(row["circle_id"], row["id"]) if row["circle_id"] else None
    here = Room(services, socket.app.state.voice_box, dict(row), send, send_sound, seat)
    if seat:
        seat.room = here
        here.watched(seat.watched())

    async def receive() -> None:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            if data := message.get("bytes"):
                if len(data) > MAX_MESSAGE:
                    return
                here.hear(from_pcm(data))
                if seat:
                    seat.sound(CANDIDATE, data)
            elif text := message.get("text"):
                here.tell(loads(text))

    talking, listening = asyncio.create_task(here.run()), asyncio.create_task(receive())
    try:
        await asyncio.wait({talking, listening}, return_when=asyncio.FIRST_COMPLETED)
        if not talking.done():
            here.leave()
            await asyncio.wait({talking}, timeout=5)
        if (
            talking.done()
            and (failed := talking.exception())
            and not isinstance(failed, Left | WebSocketDisconnect | RuntimeError)
        ):
            log.error("room_failed", error=repr(failed), exc_info=failed)
            await socket.close(1011)
        elif not listening.done():
            await socket.close(1000)
    except (WebSocketDisconnect, RuntimeError):  # it was closed while we were writing
        pass
    finally:
        services.rooms.discard(name)
        if seat:
            services.gallery.leave(seat)
        for task in (talking, listening):
            task.cancel()
        await asyncio.gather(talking, listening, return_exceptions=True)


@router.websocket("/watch")
async def watch(socket: WebSocket, ticket: str = "") -> None:
    services: Services = socket.app.state.services
    if not await welcome(socket, services):
        return
    row = await services.db.fetchrow(
        """WITH used AS (DELETE FROM ticket WHERE token_hash = $1 AND circle_id IS NOT NULL RETURNING circle_id, expires_at)
           SELECT c.id, c.host FROM used u JOIN circle c ON c.id = u.circle_id WHERE u.expires_at > now()""",
        token_hash(ticket),
    )
    await socket.accept()
    if row is None:
        await socket.close(4401)
        return
    circle: UUID = row["id"]
    watcher = services.gallery.watch(circle, row["host"])

    async def write() -> None:
        await socket.send_text(dumps({"type": "board", "rooms": services.gallery.now(circle)}))
        while True:
            message = await watcher.out.get()
            if isinstance(message, bytes):
                await socket.send_bytes(message)
            else:
                await socket.send_text(dumps(message))

    talking: tuple[Inside, bool, list[bytes]] | None = None  # to whom, a new question or not, and the sound so far

    def spoken() -> None:
        """They have finished. The candidate may answer at once, and the text follows."""
        nonlocal talking
        if talking:
            inside, new, sound = talking
            talking = None
            said = asyncio.create_task(write_down(services, watcher, b"".join(sound)))
            inside.ask(Asked(watcher.name, new, said=said))

    async def read() -> None:
        nonlocal talking
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            if data := message.get("bytes"):
                if len(data) > MAX_MESSAGE:
                    return
                if talking:
                    talking[2].append(data)
                    talking[0].voice(data)
                    if sum(map(len, talking[2])) > MAX_QUESTION:
                        spoken()
                continue
            told = loads(message.get("text") or "")
            kind, new = told.get("type"), told.get("new") is True
            if kind == "open":
                services.gallery.look(circle, watcher, as_id(told.get("id")))
            elif kind == "spoken":
                spoken()
            elif kind == "unsaid" and talking:
                talking[0].unsaid()
                talking = None
            elif inside := services.gallery.inside(circle, watcher):
                if kind == "speak" and allowed(services, circle, watcher):
                    talking = (inside, new, [])
                    inside.speak(watcher.name)
                elif kind == "ask" and allowed(services, circle, watcher):
                    if words := " ".join(str(told.get("text", "")).split())[:400]:
                        line = await socket.app.state.voice_box.line(words, inside.who, keep=False)
                        inside.ask(Asked(watcher.name, new, line))
                elif kind == "take":
                    inside.take(watcher.name)
                elif kind == "give":
                    inside.give_back()
                elif kind == "next":
                    inside.go_on()
                elif kind == "stop":
                    inside.stop()

    tasks = [asyncio.create_task(work) for work in (write(), read(), watcher.behind.wait())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if watcher.behind.is_set():  # their line is too slow, and the browser starts again from the last question
            await socket.close(4408)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if talking:
            talking[0].unsaid()
        services.gallery.unwatch(circle, watcher)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def as_id(value: Any) -> UUID | None:
    try:
        return UUID(str(value))
    except ValueError:
        return None


def allowed(services: Services, circle: UUID, watcher: Watcher) -> bool:
    try:
        services.limiter.hit(f"ask:{circle}", capacity=240, per_seconds=3600)
    except AppError as exc:
        watcher.put({"type": "trouble", "text": exc.message})
        return False
    return True


async def write_down(services: Services, watcher: Watcher, sound: bytes) -> str:
    words = await services.engine.words(from_pcm(sound))
    if not words:
        watcher.put({"type": "trouble", "text": "Your question was not understood. Is the right microphone on?"})
    return " ".join(w.text for w in words)
