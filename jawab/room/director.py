"""The conversation: who speaks when, and what is asked next.

The room sends small messages, and the web app turns them into a name that talks and a table in front of it:

    say      a line with its sound (a binary message follows), its text and the mouth positions
    hush     stop speaking, the candidate has begun to talk
    state    listening (`more`: go on, it is still the same answer) | thinking | waiting (for somebody from outside
             who asks the questions now)
    words    words that are final, each with its loudness and length; `live` words may still change
    gesture  how they react without a word: nod (a finished sentence), write (a number), lean (too quiet to
             hear), watch (a very long answer), wait (somebody asked for a moment)
    meter    pace, loudness and fillers of the last seconds (only with the coach)
    point    a point has been made (only with the coach)
    watched  who is listening from outside
    taken    somebody from outside asks the questions now, or has given them back
    voice    they are talking themselves; their sound follows in small pieces
    asked    what they have said, as text
    end      the interview is over

Whoever watches gets the same messages, with those of the coach, and can put in a question of their own.
"""

import asyncio
import contextlib
import itertools
import random
import re
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

import numpy as np
import structlog

from jawab import answers
from jawab.bank import Question, interviewer
from jawab.review import coverage, habits
from jawab.room.ear import Ear, Turn
from jawab.room.gallery import HOST, INTERVIEWER, Asked, Seat
from jawab.room.voicebox import Line, VoiceBox
from jawab.services import Services
from jawab.speech.engine import Word
from jawab.speech.measures import is_filler, measure
from jawab.speech.turns import Sound

log = structlog.get_logger("room")

LONGEST = 210.0  # seconds for one turn
RAMBLING = 110.0
THEIRS = 120.0  # seconds in which somebody who has taken over has to ask something

_REPEAT = re.compile(
    r"\b(repeat|say (that|it) again|ask (that|it) again|come again|what was the question|didn't (get|catch|hear))\b"
)
_SKIP = re.compile(r"\b(next question|skip (this|that|it)|pass on this|move on)\b")
_WAIT = re.compile(
    r"\b(give me a (moment|second|minute)|let me think|one moment|just a (second|moment)|need a (moment|second|minute))\b"
)

Send = Callable[[dict[str, Any]], Awaitable[None]]
SendSound = Callable[[bytes], Awaitable[None]]


def shown(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: w[k] for k in ("t", "v", "w", "f") if k in w} for w in words]


async def wording(ask: str | Asked) -> str:
    return ask if isinstance(ask, str) else await ask.text()


class Left(Exception):
    """The candidate has closed the window. What was answered is stored, and they can come back."""


class Room:
    def __init__(
        self,
        services: Services,
        box: VoiceBox,
        row: dict[str, Any],
        send: Send,
        send_sound: SendSound,
        seat: Seat | None = None,
    ) -> None:
        self.services = services
        self.box = box
        self.id: UUID = row["id"]
        self.person: UUID = row["person_id"]
        self.kind: str = row["kind"]
        self.coach: bool = row["coach"]
        self.who = interviewer(row["interviewer"])
        self.plan = [Question.load(q) for q in row["plan"]]
        self.send, self.send_sound = send, send_sound
        self.seat = seat
        self.ear = Ear(services.engine, on_words=self._words, on_live=self._live, on_barge=self._barge)
        self.ear.patience = self.who.patience
        self._numbers = itertools.count(1)
        self._played = asyncio.Event()
        self._playing = 0
        self._may_interrupt = False
        self._interrupted = False
        self._open = False  # the answer seems to be over, but nothing has been asked yet
        self._more = asyncio.Event()  # and then they have gone on
        self._typed: str | None = None
        self._left = False
        self._question: Question | None = None
        self._made: set[int] = set()
        self._heard: list[Word] = []
        self._watched = False
        self._acks = itertools.cycle(random.sample(self.who.heard, len(self.who.heard)))
        self._side: set[asyncio.Task[Any]] = set()
        self._skip = False  # this question is over
        self.taken = ""  # who has taken over from the interviewer
        self._voice: asyncio.Queue[bytes | None] | None = None  # while somebody from outside is talking
        self._asked: Asked | None = None  # what they want to know
        self._go_on = False  # or they want the next question of the plan
        self._over = False  # or no more questions at all
        self._waiting = False
        self._told = asyncio.Event()

    async def _tell(self, message: dict[str, Any], *, coach: bool = False) -> None:
        """To whoever watches, and to the candidate. What the coach says is only for candidates who have one."""
        if self.seat:
            self.seat.tell(message)
        if self.coach or not coach:
            await self.send(message)

    # --- Messages from the candidate --------------------------------------------------------------

    def hear(self, sound: Sound) -> None:
        self.ear.hear(sound)

    def tell(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "played" and message.get("id") == self._playing:
            self._played.set()
        elif kind == "done":
            self.ear.stop("button")
        elif kind == "next" and not self._waiting:
            self._skip = True
            self.ear.stop("next")
            self._hush()
        elif kind == "repeat":
            self.ear.stop("repeat")
        elif kind == "text":
            self._typed = str(message.get("text", ""))[:4000].strip()
            if self._typed:
                self.ear.stop("typed")
                self._hush()

    def leave(self) -> None:
        self._left = True
        self.ear.stop("left")
        self._played.set()
        self._told.set()

    def _hush(self) -> None:
        self._interrupted = True
        self._played.set()

    def _barge(self) -> None:
        if self._open:
            self._more.set()
        elif not self._may_interrupt:
            return
        if not self._interrupted:
            self._hush()

    # --- Somebody who watches and wants to ask something themselves ---------------------------------

    def watched(self, names: list[str]) -> None:
        self._note({"type": "watched", "by": names})

    def take(self, by: str) -> None:
        """From now on they ask the questions. The interviewer waits until they give them back."""
        self.taken = by
        self._note({"type": "taken", "by": by})

    def give_back(self) -> None:
        self.unsaid()
        if self.taken:
            self.taken = ""
            self._told.set()
            self._note({"type": "taken", "by": ""})

    def speak(self, by: str) -> None:
        """They begin to talk, and everybody else is quiet. The candidate hears them as in a telephone call."""
        self.unsaid()
        voice = self._voice = asyncio.Queue()

        async def pass_on() -> None:
            with contextlib.suppress(Exception):  # the candidate may have left in the meantime
                await self._tell({"type": "voice", "by": by})
                while sound := await voice.get():
                    await self.send_sound(HOST + sound)

        self.services.later(pass_on())
        self._interrupt("asked")

    def voice(self, sound: bytes) -> None:
        if self._voice:
            self._voice.put_nowait(sound)

    def unsaid(self) -> None:
        """They have changed their mind, or their line is gone."""
        if self._voice:
            self._voice.put_nowait(None)
            self._voice = None
            self._told.set()

    def ask(self, asked: Asked) -> None:
        """Their question. Whatever is going on ends here."""
        self._asked = asked
        self.unsaid()
        self._interrupt("asked")

    def go_on(self) -> None:
        self._go_on = self._skip = True
        self._interrupt("next")

    def stop(self) -> None:
        """That is enough. The report is written about the answers that are there."""
        self._over = True
        self._interrupt("next")

    def _interrupt(self, reason: str) -> None:
        self._told.set()
        self.ear.stop(reason)
        self._hush()

    def _note(self, message: dict[str, Any]) -> None:
        async def tell() -> None:
            with contextlib.suppress(Exception):  # the candidate may have left in the meantime
                await self._tell(message)

        self.services.later(tell())

    def _decision(self) -> str:
        """What somebody from outside wants: an answer to their own question, the next of the plan, or the end."""
        return "end" if self._over else "ask" if self._asked else "go on" if self._go_on else ""

    def _take_question(self) -> Asked | None:
        asked, self._asked = self._asked, None
        return asked

    def _undecided(self) -> bool:
        return bool(self.taken or self._voice) and not self._decision() and not self._left

    async def _outside(self) -> None:
        """Whoever has taken over decides how it goes on, and gets time to think about it."""
        said_so = False
        while True:
            self._told.clear()
            if not self._undecided():
                break
            self._waiting = True
            if not said_so and not self._voice:
                said_so = True
                await self._tell({"type": "state", "state": "waiting"})
                continue  # they may have decided in the meantime
            try:
                async with asyncio.timeout(THEIRS):
                    await self._told.wait()
            except TimeoutError:
                self.give_back()
        self._waiting = False
        if self._left:
            raise Left

    # --- What the interviewer does ----------------------------------------------------------------

    async def _say(self, text: str, *, keep: bool = True, interruptible: bool = True, question: bool = False) -> None:
        await self._speak(
            await self.box.line(text, self.who, keep=keep), interruptible=interruptible, question=question
        )

    async def _speak(self, line: Line, *, interruptible: bool, question: bool = False) -> None:
        if self._left:
            raise Left
        if self._voice:  # somebody from outside is talking
            return
        self._playing = next(self._numbers)
        self._played.clear()
        self._interrupted = False
        self.ear.forget()
        await self._tell({
            "type": "say", "id": self._playing, "text": line.text, "seconds": round(line.seconds, 2), "mouth": line.mouth,
            "question": question,
        })  # fmt: skip
        if self.seat:
            self.seat.sound(INTERVIEWER, line.pcm)
        await self.send_sound(INTERVIEWER + line.pcm)
        # Somebody who says "mm" during the first words does not want to interrupt.
        self._may_interrupt = False
        try:
            async with asyncio.timeout(line.seconds + 4):
                if interruptible and line.seconds > 1.5:
                    await asyncio.sleep(min(1.2, line.seconds / 3))
                    self._may_interrupt = True
                await self._played.wait()
        except TimeoutError:
            pass
        finally:
            self._may_interrupt = False
        if self._left:
            raise Left
        if self._interrupted:
            await self._tell({"type": "hush"})

    async def _gesture(self, kind: str) -> None:
        await self._tell({"type": "gesture", "kind": kind})

    # --- What the interviewer hears ---------------------------------------------------------------

    async def _live(self, words: list[Word], sound: Sound, start: float) -> None:
        known = len(self._heard)
        _, typed = await asyncio.to_thread(measure, sound, [w.later(-start) for w in words])
        if known == len(self._heard):  # or these words have become final in the meantime
            await self._tell({"type": "words", "live": shown(typed)})

    async def _words(self, words: list[Word], sound: Sound, start: float) -> None:
        self._heard += words
        m, typed = await asyncio.to_thread(measure, sound, [w.later(-start) for w in words])
        await self._tell({"type": "words", "final": shown(typed)})
        said = self._heard[-1].end - self._heard[0].start
        if m.loud < -42:
            await self._gesture("lean")
        elif said > RAMBLING and not self._watched:
            self._watched = True
            await self._gesture("watch")
        elif habits.has_number([w.text for w in words]):
            await self._gesture("write")
        elif words[-1].text.endswith((".", "?", "!")) and len(words) > 5:
            await self._gesture("nod")
        task = asyncio.create_task(self._tick())
        self._side.add(task)
        task.add_done_callback(self._side.discard)
        fillers = sum(is_filler(w.text) for w in self._heard)
        await self._tell(
            {"type": "meter", "pace": m.pace, "loud": m.loud, "fillers": fillers, "seconds": round(said)}, coach=True
        )

    async def _tick(self) -> None:
        """Which points are made already? The coach ticks them off, and the next question gets ready."""
        question = self._question
        if question is None or not question.points or len(self._heard) < 8:
            return
        found = await coverage.cover(self.services.engine, [w.text for w in self._heard], question.points)
        for n, c in enumerate(found):
            if c.covered and n not in self._made and self._question is question:
                self._made.add(n)
                await self._tell({"type": "point", "n": n}, coach=True)
        missing = [n for n in range(len(question.points)) if n not in self._made]
        if missing and self.kind != "retake" and self._question is question:
            await self.box.line(question.points[missing[0]].probe, self.who)

    async def _listen(self, *, more: bool = False) -> Turn:
        if not more:
            self._heard, self._watched = [], False
        if self._voice or self._asked or self._skip or self._over:  # while the interviewer was still talking
            return Turn(np.zeros(0, np.float32), [], "asked" if self._voice or self._asked else "next")
        state = {"type": "state", "state": "listening"}
        await self._tell(state | {"more": True} if more else state)
        turn = await self.ear.turn(LONGEST, more=more)
        if self._left:
            raise Left
        if turn.reason == "typed" and self._typed:
            words = [Word(w, 0, 0) for w in self._typed.split()]
            self._typed = None
            return Turn(np.zeros(0, np.float32), words, "typed", typed=True)
        return turn

    async def _answer(self, ask: str | Asked, *, more: bool = False) -> Turn:
        """One answer to one question. Asking for a repeat or for a moment is not an answer."""
        nudged = False
        while True:
            turn = await self._listen(more=more)
            more = False
            said = turn.text.lower()
            short = len(turn.words) <= 12
            if turn.reason == "asked":
                await self._outside()
                if turn.words or self._decision():
                    return turn
                await self._say(await wording(ask), question=True)  # they did not want to ask anything after all
                continue
            if turn.reason == "repeat" or (short and _REPEAT.search(said)):
                await self._say("Of course." if self.who.probes == 1 else "Sure.", interruptible=False)
                await self._say(await wording(ask), question=True)
            elif turn.reason == "next" or (short and _SKIP.search(said)):
                return Turn(turn.sound, [] if turn.reason == "next" and short else turn.words, "next", turn.typed)
            elif short and _WAIT.search(said):
                await self._gesture("wait")
                await self._say("Take your time.", interruptible=False)
            elif turn.reason == "silent" and self.taken:
                continue  # somebody is there who can help
            elif turn.reason == "silent":
                if nudged:
                    await self._say("No problem. Let's go on.", interruptible=False)
                    return Turn(turn.sound, [], "next")
                nudged = True
                await self._gesture("lean")
                await self._say("Take your time. You can also ask me to repeat the question.", interruptible=False)
            elif turn.words or turn.reason == "button":
                return turn

    # --- The interview ----------------------------------------------------------------------------

    async def run(self) -> None:
        db = self.services.db
        done = {r["no"] for r in await db.fetch("SELECT no FROM answer WHERE interview_id = $1", self.id)}
        await db.execute("UPDATE interview SET status = 'running' WHERE id = $1 AND status = 'ready'", self.id)
        # Questions from outside that were left without an answer are forgotten when somebody comes back.
        self.plan = [q for n, q in enumerate(self.plan) if n in done or q.id != "own"]
        left = [n for n in range(len(self.plan)) if n not in done]
        if self.kind == "interview":
            ahead = asyncio.create_task(self.box.line(self.plan[left[0]].ask, self.who)) if left else None
            await self._say("Good, you are back. Let's go on." if done else self.who.hello, interruptible=False)
            if ahead:
                await ahead
        n = left[0] if left else len(self.plan)
        while True:
            await self._outside()
            if self._asked:
                line = self._asked.line
                own = Question("own", f"Asked by {self._asked.by}", line.text if line else "", [])
                await self._replan([*self.plan[:n], own, *self.plan[n:]])
            elif self._over or n == len(self.plan):
                break
            if await self._ask(n):
                n += 1
        if self.kind == "interview":
            await self._say(self.who.bye, interruptible=False)
        await answers.finish(self.services, self.id)
        await self._tell({"type": "end"})

    async def _replan(self, plan: list[Question]) -> None:
        self.plan = plan
        await self.services.db.execute(
            "UPDATE interview SET plan = $2 WHERE id = $1", self.id, [q.dump() for q in plan]
        )

    async def _ask(self, n: int) -> bool:
        """One question, with everything that is asked about its answer. False: there was no answer, and it is not
        the candidate's fault. Then the question is taken out, or it comes after the one that was put before it."""
        question = self._question = self.plan[n]
        own = self._take_question()
        self._made, self._skip, self._go_on = set(), False, False
        opening = {
            "type": "question", "no": n, "of": len(self.plan), "topic": question.topic, "ask": question.ask,
            "points": [p.say for p in question.points], "by": own.by if own else "",
        }  # fmt: skip
        if self.seat:
            self.seat.tell(opening)
        await self.send(opening if self.coach else opening | {"points": []})
        ask: str | Asked = own or question.ask
        if own:
            await self._put(own)
        else:
            await self._say(question.ask, question=True)
        after = self.plan[n + 1].ask if n + 1 < len(self.plan) else self.who.bye
        turn = await self._answer(ask)
        # While the next line is prepared, nobody waits for it.
        self.services.later(self.box.line(after, self.who))
        turns: list[dict[str, Any]] = []
        points: list[dict[str, Any]] = []
        probed = 0
        if not turn.words and (wanted := self._decision()):
            self._question = None
            if own or wanted == "go on":
                await self._replan(self.plan[:n] + self.plan[n + 1 :])
            return False
        while True:
            await self._tell({"type": "state", "state": "thinking"})
            if turn.words or not turns:
                turn, points = await self._take_in(question, turns, ask, turn)
            await self._outside()
            wanted = self._decision()
            if wanted in ("end", "go on") or (self._asked and self._asked.new):
                break
            if more := self._take_question():
                ask = more
                await self._tell({"type": "probe", "ask": more.line.text if more.line else "", "by": more.by})
                await self._put(more)
            elif self._skip or turn.reason == "next":
                break
            else:
                missing = [i for i, p in enumerate(points) if not p["covered"]]
                probes = self.who.probes if self.kind == "interview" else 0 if self.kind == "retake" else 1
                if not turns[0]["words"] or not missing or probed >= probes:
                    break
                probed += 1
                ask = await self._probe(question, turns, missing)
                await self._tell({"type": "probe", "ask": ask, "by": ""})
                await self._say(ask, keep=ask in {p.probe for p in question.points}, question=True)
            turn = await self._answer(ask)
        for task in list(self._side):
            task.cancel()
        self._question = None
        if own and not question.ask:
            question.ask = await own.text()
            await self._replan(self.plan)
        await answers.save(self.services, self.person, self.id, n, question, turns, points)
        await self._tell({"type": "saved", "no": n})
        return True

    async def _put(self, asked: Asked) -> None:
        """What somebody has said with their own voice does not have to be said again."""
        if asked.line:
            await self._speak(asked.line, interruptible=True, question=True)
            return
        self.ear.forget()

        async def write_down() -> None:
            text = await asked.text()
            with contextlib.suppress(Exception):  # the candidate may have left in the meantime
                await self._tell({"type": "asked", "ask": text})

        self.services.later(write_down())

    async def _take_in(
        self, question: Question, turns: list[dict[str, Any]], ask: str | Asked, turn: Turn
    ) -> tuple[Turn, list[dict[str, Any]]]:
        """Show that the answer was heard, and look for the points in it. Whoever goes on talking in this moment was
        only thinking. Then the interviewer is quiet again, and both parts are one answer."""
        known = 0
        while True:
            self._open = turn.reason == "finished"
            self._more.clear()
            work = asyncio.create_task(self._consider(question, turns, ask, turn))
            if len(turn.words) > known and turn.reason not in ("next", "asked") and not self.taken:
                if turn.reason == "long":
                    await self._say("Sorry, I have to stop you there.", interruptible=False)
                elif self.kind != "retake":
                    await self._say(next(self._acks), interruptible=False)
            known = len(turn.words)
            went_on = asyncio.create_task(self._more.wait())
            await asyncio.wait({work, went_on}, return_when=asyncio.FIRST_COMPLETED)
            went_on.cancel()
            more = self._open and (self._more.is_set() or self.ear.talking)
            self._open = False
            if not more or self._voice or self._asked or self._skip or self._over:
                break
            work.cancel()
            self.ear.patience = min(self.ear.patience * 1.15, self.who.patience * 1.6)  # they need longer than others
            turn = await self._answer(ask, more=True)
            await self._tell({"type": "state", "state": "thinking"})
        self.ear.close()
        said, points = await work
        turns.append(said)
        return turn, points

    async def _consider(
        self, question: Question, turns: list[dict[str, Any]], ask: str | Asked, turn: Turn
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        said = await answers.write_down(await wording(ask), turn)
        if not isinstance(ask, str):
            said["by"] = ask.by
        return said, await answers.judge(self.services, question, [*turns, said])

    async def _probe(self, question: Question, turns: list[dict[str, Any]], missing: list[int]) -> str:
        used = {t["ask"] for t in turns}
        point = next(
            (question.points[i] for i in missing if question.points[i].probe not in used), question.points[missing[0]]
        )
        if self.services.claude.on and turns[0]["words"]:
            asked = await self.services.claude.probe(question, " ".join(answers.together(turns)), point)
            if asked:
                return asked
        return point.probe
