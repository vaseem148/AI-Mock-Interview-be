"""A candidate for the room: listens, waits for their turn, and says the next line."""

import asyncio
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from conftest import WEB, Browser
from fakes import FakeEngine, silence
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from jawab.room.gallery import INTERVIEWER
from jawab.speech.sound import to_pcm
from jawab.speech.turns import Sound


@dataclass
class Visit:
    messages: list[dict[str, Any]] = field(default_factory=list)
    code: int | None = None
    sound: defaultdict[bytes, bytes] = field(default_factory=lambda: defaultdict(bytes))

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [m for m in self.messages if m["type"] == kind]

    @property
    def said(self) -> list[str]:
        return [m["text"] for m in self.of("say")]


async def send(room: ClientConnection, sound: Sound) -> None:
    data = to_pcm(sound)
    for at in range(0, len(data), 6400):
        await room.send(data[at : at + 6400])


async def ticket(b: Browser, interview: str) -> str:
    return str((await b.ok("POST", f"interviews/{interview}/ticket"))["ticket"])


async def visit(
    address: str,
    b: Browser,
    engine: FakeEngine,
    interview: str,
    lines: list[Any],
    *,
    late: Sequence[str] = (),
    stay: bool = True,
) -> Visit:
    """`lines`: a text to say, a dict to send, or a number of seconds to be silent. When they are used up, leave.
    `late`: what they say when the interviewer already thinks that they have finished."""
    seen, left, more = Visit(), list(lines), list(late)
    async with connect(f"{address}/api/room?ticket={await ticket(b, interview)}", max_size=None, origin=WEB) as room:  # type: ignore[arg-type]
        try:
            async with asyncio.timeout(20):
                async for raw in room:
                    if isinstance(raw, bytes):
                        seen.sound[raw[:2]] += raw[2:]
                        if raw[:2] != INTERVIEWER:
                            continue
                        await room.send(json.dumps({"type": "played", "id": seen.of("say")[-1]["id"]}))
                        continue
                    m = json.loads(raw)
                    seen.messages.append(m)
                    if m["type"] == "state" and m["state"] == "thinking" and more:
                        await send(room, engine.voice(more.pop(0)))
                        await send(room, silence(6))
                    if m["type"] == "state" and m["state"] == "listening" and "more" not in m:
                        if not left:
                            if stay:
                                raise AssertionError(f"nothing left to say, after {seen.said}")
                            break
                        line = left.pop(0)
                        if isinstance(line, str):
                            await send(room, silence(0.4))
                            await send(room, engine.voice(line))
                            await send(room, silence(6))
                        elif isinstance(line, dict):
                            await room.send(json.dumps(line))
                        else:
                            await send(room, silence(line))
        except ConnectionClosed:
            pass
    seen.code = room.close_code
    return seen
