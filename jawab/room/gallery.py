"""Watching the rooms of a group, for the one person who invited the others.

A room tells its seat everything that it tells the candidate. The seat keeps what has happened since the last
question, so that somebody who comes in later sees how it got there, and a few numbers for the overview.
"""

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import UUID

import numpy as np

from jawab.bank import Interviewer
from jawab.room.voicebox import Line

# The first two bytes of every message with sound: whose voice it is. 16 bit; the interviewer has 24 kHz, the others 16.
CANDIDATE, INTERVIEWER, HOST = b"\x01\x00", b"\x02\x00", b"\x03\x00"
QUEUE = 300


@dataclass
class Asked:
    """A question of somebody who watches. They have typed it, and the interviewer says it, or they have said it
    themselves, and the recogniser is still writing it down while the candidate begins to answer."""

    by: str
    new: bool  # a question of its own, or a second one about the answer that they have just heard
    line: Line | None = None
    said: asyncio.Task[str] | None = None

    async def text(self) -> str:
        if self.line:
            return self.line.text
        return (self.said and await self.said) or "(This question was not understood.)"


class Inside(Protocol):
    """What somebody who watches can do to a room."""

    who: Interviewer

    def watched(self, names: list[str]) -> None: ...
    def take(self, by: str) -> None: ...
    def give_back(self) -> None: ...
    def speak(self, by: str) -> None: ...
    def voice(self, sound: bytes) -> None: ...
    def unsaid(self) -> None: ...
    def ask(self, asked: Asked) -> None: ...
    def go_on(self) -> None: ...
    def stop(self) -> None: ...


class Watcher:
    """One open window of the person who watches."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.at: UUID | None = None  # the room that they look into
        self.out: asyncio.Queue[dict[str, Any] | bytes] = asyncio.Queue()
        self.behind = asyncio.Event()

    def put(self, message: dict[str, Any] | bytes) -> None:
        if self.out.qsize() < QUEUE:
            self.out.put_nowait(message)
        elif not isinstance(message, bytes):  # sound that comes too late is left out, but a message must not be missing
            self.behind.set()


@dataclass(eq=False)
class Seat:
    """One interview that is taking place."""

    gallery: "Gallery"
    circle: UUID
    interview: UUID
    room: Inside | None = None
    log: list[dict[str, Any]] = field(default_factory=list)
    phase: str = "opening"
    no: int = 0
    of: int = 1
    ask: str = ""
    made: int = 0
    points: int = 0
    words: int = 0
    pace: int = 0
    fillers: int = 0
    taken: str = ""
    _loud: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            k: getattr(self, k)
            for k in ("phase", "no", "of", "ask", "made", "points", "words", "pace", "fillers", "taken")
        }

    def tell(self, m: dict[str, Any]) -> None:
        kind = m["type"]
        if kind == "question":
            self.log.clear()
            self.no, self.of, self.ask = m["no"], m["of"], m["ask"]
            self.made, self.points = 0, len(m["points"])
        elif kind == "say":
            self.phase = "talking"
        elif kind == "state":
            self.phase = m["state"]
        elif kind == "words" and "final" in m:
            self.words += len(m["final"])
            self.fillers += sum(bool(w.get("f")) for w in m["final"])
        elif kind == "meter":
            self.pace = m["pace"] or self.pace
        elif kind == "point":
            self.made += 1
        elif kind in ("probe", "asked"):
            self.ask = m["ask"]
        elif kind == "taken":
            self.taken = m["by"]
        elif kind == "voice":
            self.phase = "asking"
        elif kind == "end":
            self.phase = "over"
        if kind not in ("gesture", "hush") and "live" not in m:
            self.log.append(m)
        for w in self.gallery.watchers.get(self.circle, ()):
            if w.at == self.interview:
                w.put({"type": "feed", "m": m})
            if kind == "saved":
                w.put({"type": "changed"})
            elif kind not in ("gesture", "hush") and "live" not in m:
                w.put({"type": "room", "id": str(self.interview), "now": self.summary()})

    def sound(self, whose: bytes, pcm: bytes) -> None:
        """Only somebody who looks into this room hears it. Everybody else sees how loud it is."""
        watchers = self.gallery.watchers.get(self.circle)
        if not watchers:
            return
        if whose == CANDIDATE:
            samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2")
            loud = float(np.sqrt((samples.astype(np.float32) ** 2).mean())) / 32_768 if len(samples) else 0.0
            level = round(min(9.0, max(0.0, 20 * np.log10(loud + 1e-5) + 48) / 3.4)) if self.phase == "listening" else 0
            if level or self._loud:
                for w in watchers:
                    w.put({"type": "level", "id": str(self.interview), "level": level})
            self._loud = level
        for w in watchers:
            if w.at == self.interview:
                w.put(whose + pcm)

    def watched(self) -> list[str]:
        return sorted({w.name for w in self.gallery.watchers.get(self.circle, ()) if w.at == self.interview})


class Gallery:
    def __init__(self) -> None:
        self.seats: dict[UUID, Seat] = {}
        self.watchers: defaultdict[UUID, set[Watcher]] = defaultdict(set)

    def sit(self, circle: UUID, interview: UUID, room: Inside | None = None) -> Seat:
        seat = self.seats[interview] = Seat(self, circle, interview, room)
        self.changed(circle)
        return seat

    def leave(self, seat: Seat) -> None:
        if self.seats.get(seat.interview) is seat:
            del self.seats[seat.interview]
        self.changed(seat.circle)

    def changed(self, circle: UUID) -> None:
        """Somebody came, went or finished: the list has to be read again."""
        for w in self.watchers.get(circle, ()):
            w.put({"type": "changed"})

    def close(self, circle: UUID) -> None:
        """The group is gone. Whoever watches has to leave, and the candidates go on by themselves."""
        for w in self.watchers.get(circle, ()):
            w.behind.set()

    def now(self, circle: UUID) -> dict[str, dict[str, Any]]:
        return {str(s.interview): s.summary() for s in self.seats.values() if s.circle == circle}

    def watch(self, circle: UUID, name: str) -> Watcher:
        watcher = Watcher(name)
        self.watchers[circle].add(watcher)
        return watcher

    def look(self, circle: UUID, watcher: Watcher, interview: UUID | None) -> Seat | None:
        """Go to the door of a room, or away from it. The candidate is told."""
        before = watcher.at
        watcher.at = interview
        for name in {before, interview}:
            seat = self.seats.get(name) if name else None
            if seat and seat.circle == circle and seat.room and before != interview:
                seat.room.watched(seat.watched())
        seat = self.seats.get(interview) if interview else None
        if seat is None or seat.circle != circle:
            return None
        for m in seat.log:
            watcher.put({"type": "feed", "m": m, "old": True})
        return seat

    def inside(self, circle: UUID, watcher: Watcher) -> Inside | None:
        seat = self.seats.get(watcher.at) if watcher.at else None
        return seat.room if seat and seat.circle == circle else None

    def unwatch(self, circle: UUID, watcher: Watcher) -> None:
        """Rooms that nobody looks after any more go back to their interviewer."""
        self.watchers[circle].discard(watcher)
        self.look(circle, watcher, None)
        if not self.watchers[circle]:
            del self.watchers[circle]
            for seat in self.seats.values():
                if seat.circle == circle and seat.room:
                    seat.room.give_back()
