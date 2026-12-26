"""Four sample candidates who answer at the same time, so that somebody who is alone can see a full group.

Their answers were recorded before (`record.py`) and are played in real time. Whoever watches gets the same
messages as from a real room, and may interrupt. New questions a recording cannot answer, and it says so.
"""

import asyncio
import contextlib
import gzip
import io
import itertools
import json
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any
from uuid import UUID

from jawab import answers
from jawab.bank import Question, interviewer
from jawab.core.errors import AppError
from jawab.demo.clone import FOLDER
from jawab.room.director import shown
from jawab.room.ear import Turn
from jawab.room.gallery import CANDIDATE, INTERVIEWER, Asked, Seat
from jawab.room.voicebox import Line, VoiceBox
from jawab.services import Services
from jawab.speech.engine import Word
from jawab.speech.sound import to_pcm
from jawab.speech.turns import RATE, Sound

TITLE = "Backend class (sample)"
STEP = RATE // 10  # a tenth of a second of sound at a time
AFTER = 5.0  # seconds between two candidates


@lru_cache(maxsize=1)
def crowd() -> list[dict[str, Any]]:
    file = FOLDER / "crowd.json.gz"
    if not file.exists():
        return []
    found: list[dict[str, Any]] = json.loads(gzip.decompress(file.read_bytes()))
    return found


def sound_of(file: str) -> Sound:
    import soundfile

    sound: Sound = soundfile.read(io.BytesIO((FOLDER / "audio" / file).read_bytes()), dtype="float32")[0]
    return sound


async def come(services: Services, box: VoiceBox, person: dict[str, Any], code: str) -> UUID:
    """Make the sample group, and let them in one after the other."""
    parts = crowd()
    if not services.engine.ready or not parts:
        raise AppError("NOT_READY", "The voices are still loading. Try again in half a minute.", 503)
    plan = [a["question"] for a in parts[0]["answers"]]
    until = person["expires_at"] or datetime.now(UTC) + timedelta(days=services.settings.guest_days)
    players = []
    async with services.db.transaction() as conn:
        circle: UUID = await conn.fetchval(
            """INSERT INTO circle (owner_id, title, host, track, interviewer, plan, code, open, sample)
               VALUES ($1, $2, $3, 'backend', 'meera', $4, $5, false, true) RETURNING id""",
            person["id"], TITLE, person["name"] or "You", plan, code,
        )  # fmt: skip
        for n, part in enumerate(parts):
            who = await conn.fetchval(
                "INSERT INTO person (name, expires_at) VALUES ($1, $2) RETURNING id", part["name"], until
            )
            made = await conn.fetchval(
                """INSERT INTO interview (person_id, track, title, interviewer, plan, status, sample, circle_id, candidate, created_at)
                   VALUES ($1, 'backend', $2, 'meera', $3, 'running', true, $4, $5, now() + $6 * interval '1 second') RETURNING id""",
                who, TITLE, plan, circle, part["name"], n,
            )  # fmt: skip
            players.append((made, who, part))
    for n, (made, who, part) in enumerate(players):
        player = Player(services, box, services.gallery.sit(circle, made), who, part)
        player.task = services.later(player.run(n * AFTER))
    return circle


def leave(services: Services, circle: UUID) -> None:
    for seat in list(services.gallery.seats.values()):
        if seat.circle == circle and isinstance(seat.room, Player) and seat.room.task:
            seat.room.task.cancel()


class Player:
    """A room in which a recording answers."""

    def __init__(self, services: Services, box: VoiceBox, seat: Seat, person: UUID, part: dict[str, Any]) -> None:
        self.services, self.box, self.seat, self.person, self.part = services, box, seat, person, part
        self.who = interviewer("meera")
        self.task: asyncio.Task[Any] | None = None
        self.taken = ""
        self._voice = False
        self._asked: Asked | None = None
        self._go_on = self._over = False
        self._told = asyncio.Event()
        self._numbers = itertools.count(1)
        self._fillers = 0
        seat.room = self

    # --- What somebody who watches can do ----------------------------------------------------------

    def watched(self, names: list[str]) -> None:
        self.seat.tell({"type": "watched", "by": names})

    def take(self, by: str) -> None:
        self.taken = by
        self.seat.tell({"type": "taken", "by": by})

    def give_back(self) -> None:
        if self.taken:
            self.taken = ""
            self.seat.tell({"type": "taken", "by": ""})
            self._told.set()

    def speak(self, by: str) -> None:
        self._voice = True
        self.seat.tell({"type": "voice", "by": by})
        self._told.set()

    def voice(self, sound: bytes) -> None: ...

    def unsaid(self) -> None:
        self._voice = False
        self._told.set()

    def ask(self, asked: Asked) -> None:
        self._voice, self._asked = False, asked
        self._told.set()

    def go_on(self) -> None:
        self._go_on = True
        self._told.set()

    def stop(self) -> None:
        self._over = True
        self._told.set()

    # --- The interview ----------------------------------------------------------------------------

    async def run(self, after: float) -> None:
        try:
            await asyncio.sleep(after)
            for n, answer in enumerate(self.part["answers"]):
                await self._outside()
                if self._over:
                    break
                await self._question(n, answer)
            await answers.finish(self.services, self.seat.interview)
            self.seat.tell({"type": "end"})
        finally:
            self.services.gallery.leave(self.seat)

    async def _question(self, n: int, answer: dict[str, Any]) -> None:
        question = Question.load(answer["question"])
        self._go_on, self._fillers = False, 0
        self.seat.tell({
            "type": "question", "no": n, "of": len(self.part["answers"]), "topic": question.topic, "ask": question.ask,
            "points": [p.say for p in question.points], "by": "",
        })  # fmt: skip
        said, turns = 0, list[dict[str, Any]]()
        for k, turn in enumerate(answer["turns"]):
            if k:
                self.seat.tell({"type": "probe", "ask": turn["ask"], "by": ""})
            await self._say(await self.box.line(turn["ask"], self.who), question=True)
            sound, before = await asyncio.to_thread(sound_of, turn["audio"]), said
            words = await self._speak(sound, turn["words"], answer["points"], before)
            said += words
            self.seat.tell({"type": "state", "state": "thinking"})
            if words:
                heard = [Word(w["t"], w["s"], w["e"]) for w in turn["words"][:words]]
                part = Turn(sound[: int((heard[-1].end + 0.4) * RATE)], heard)
                turns.append(await answers.write_down(turn["ask"], part))
            if self._go_on or self._over:
                break
            if not self.taken:
                await self._say(await self.box.line(self.who.heard[(n + k) % len(self.who.heard)], self.who))
        if turns:
            points = [
                p if p["covered"] and p["to"] < said else p | {"covered": False, "helped": False}
                for p in answer["points"]
            ]
            await answers.save(self.services, self.person, self.seat.interview, n, question, turns, points)
            self.seat.tell({"type": "saved", "no": n})

    async def _say(self, line: Line, *, question: bool = False) -> None:
        self.seat.tell({
            "type": "say", "id": next(self._numbers), "text": line.text, "seconds": round(line.seconds, 2), "mouth": line.mouth,
            "question": question,
        })  # fmt: skip
        self.seat.sound(INTERVIEWER, line.pcm)
        self._told.clear()
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(line.seconds + 0.25):
                await self._told.wait()
                self.seat.tell({"type": "hush"})

    async def _speak(self, sound: Sound, words: list[dict[str, Any]], points: list[dict[str, Any]], before: int) -> int:
        """Play an answer, and go on where it was when somebody interrupts it. How many words were said?"""
        at = said = 0
        while at < len(sound) and not (self._go_on or self._over):
            at, said = await self._play(sound, words, points, before, at, said)
            await self._outside()
        return said

    async def _play(self, sound: Sound, words: list[dict[str, Any]], points: list[dict[str, Any]], before: int,
                    at: int, said: int) -> tuple[int, int]:  # fmt: skip
        self.seat.tell({"type": "state", "state": "listening"})
        clock = asyncio.get_running_loop().time
        start, first, final = clock() - at / RATE, said, said
        self._told.clear()
        while at < len(sound) and not self._told.is_set():
            self.seat.sound(CANDIDATE, to_pcm(sound[at : at + STEP]))
            at += STEP
            known = said
            while said < len(words) and words[said]["e"] <= at / RATE:
                said += 1
            if said > known:
                pause = said == len(words) or words[said]["s"] - words[said - 1]["e"] > 0.4
                if pause or words[said - 1]["t"].endswith((".", "?", "!")):
                    self._final(words[final:said], words[first]["s"], points, before + said)
                    final = said
                elif (said - final) % 2 == 0:
                    self.seat.tell({"type": "words", "live": shown(words[final:said])})
            await asyncio.sleep(max(0.0, start + at / RATE - clock()))
        if said > final:
            self._final(words[final:said], words[first]["s"], points, before + said)
        return at, said

    def _final(self, words: list[dict[str, Any]], since: float, points: list[dict[str, Any]], said: int) -> None:
        self.seat.tell({"type": "words", "final": shown(words)})
        fillers = sum(bool(w.get("f")) for w in words)
        self._fillers += fillers
        took = words[-1]["e"] - words[0]["s"]
        self.seat.tell({
            "type": "meter", "pace": round((len(words) - fillers) / took * 60) if len(words) > 4 else 0, "loud": -24.0,
            "fillers": self._fillers, "seconds": round(words[-1]["e"] - since),
        })  # fmt: skip
        for n, p in enumerate(points):
            if p["covered"] and said - len(words) <= p["to"] < said:
                self.seat.tell({"type": "point", "n": n})

    async def _outside(self) -> None:
        """Somebody asks something else, or has taken over and thinks about it."""
        while True:
            self._told.clear()
            if self._voice:
                await self._told.wait()
            elif self._asked:
                asked, self._asked = self._asked, None
                self.seat.tell({"type": "probe", "ask": await asked.text(), "by": asked.by})
                if asked.line:
                    await self._say(asked.line, question=True)
                sorry = self.part["sorry"]
                await self._play(await asyncio.to_thread(sound_of, sorry["audio"]), sorry["words"], [], 0, 0, 0)
            elif self.taken and not (self._go_on or self._over):
                self.seat.tell({"type": "state", "state": "waiting"})
                try:
                    async with asyncio.timeout(60):
                        await self._told.wait()
                except TimeoutError:
                    self.give_back()
            else:
                return
