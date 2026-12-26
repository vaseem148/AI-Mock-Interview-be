"""Listening to one person: where words begin and end, what they are, and when it is my turn.

Time is counted in sound and not on the clock. Whatever the network does, a pause of a second is a
second of silence in the recording, and the tests can speak faster than real time.
"""

import asyncio
import itertools
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np

from jawab.speech.engine import Engine, Word
from jawab.speech.turns import FRAME, RATE, Sound

FRAME_SECONDS = FRAME / RATE
VOICE = 0.5
SEGMENT_PAUSE = 0.4  # a pause of this length closes a segment, and its words are final
SEGMENT_MAX = 14.0
TAIL = 0.25  # silence that the model gets with the last words; with more it takes everybody for undecided
SURE_WAIT, LIKELY_WAIT, UNSURE_WAIT = 1.1, 2.0, 3.6
# "... and I shipped it, so" is not the end, whatever the recogniser puts behind it.
OPEN_ENDS = frozenset(
    [
        "and",
        "or",
        "but",
        "so",
        "because",
        "then",
        "the",
        "a",
        "an",
        "to",
        "of",
        "with",
        "for",
        "um",
        "uh",
        "which",
        "that",
        "if",
        "when",
        "as",
    ]
)
LIVE_EVERY = 1.0
BARGE_FRAMES = 12  # voiced frames out of the last 16 that count as interrupting
RECENT = 94  # frames, three seconds: what is kept of the time before we listened
GAP = 12  # silent frames in front of the first word of somebody who is talking already
NOTHING = 14.0  # silence before the interviewer helps
MARGIN = 0.25


@dataclass
class Turn:
    """Everything somebody said until it was the other one's turn."""

    sound: Sound
    words: list[Word]
    reason: str = "finished"  # finished, button, silent, long
    typed: bool = False

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class _State:
    frames: list[Sound] = field(default_factory=list)
    voiced: list[bool] = field(default_factory=list)
    segment: int | None = None  # frame at which the open segment starts
    last_voice: int = -1  # last frame with a voice
    cut: bool = False  # the last segment was closed in the middle of speech
    words: list[Word] = field(default_factory=list)


class Ear:
    def __init__(
        self,
        engine: Engine,
        *,
        on_words: Callable[[list[Word], Sound, float], Awaitable[None]],
        on_live: Callable[[list[Word], Sound, float], Awaitable[None]],
        on_barge: Callable[[], None],
    ) -> None:
        self.engine = engine
        self.patience = 1.0
        self.on_words, self.on_live, self.on_barge = on_words, on_live, on_barge
        self._voice = engine.listen()
        self._rest: Sound = np.zeros(0, np.float32)
        self._recent: deque[tuple[Sound, bool]] = deque(maxlen=RECENT)
        self._state: _State | None = None
        self._last: _State | None = None  # the turn that seems to be over, as long as it can still go on
        self._arrived = asyncio.Event()
        self.stopped: str | None = None

    # --- Sound comes in ---------------------------------------------------------------------------

    def hear(self, sound: Sound) -> None:
        self._rest = np.concatenate([self._rest, sound])
        while len(self._rest) >= FRAME:
            frame, self._rest = self._rest[:FRAME], self._rest[FRAME:]
            voiced = self._voice(frame) >= VOICE
            if self._state is None:
                self._recent.append((frame, voiced))
                if self._last:
                    self._add(self._last, frame, voiced)
                if self._voiced(16) >= BARGE_FRAMES:
                    self.on_barge()
            else:
                self._add(self._state, frame, voiced)
        self._arrived.set()

    def _voiced(self, last: int) -> int:
        return sum(v for _, v in itertools.islice(reversed(self._recent), last))

    @property
    def talking(self) -> bool:
        """Somebody is in the middle of a word, although nobody listens."""
        return self._voiced(8) >= 5

    @staticmethod
    def _add(state: _State, frame: Sound, voiced: bool) -> None:
        state.frames.append(frame)
        state.voiced.append(voiced)
        n = len(state.frames) - 1
        if voiced:
            state.last_voice = n
            # One voiced frame can be a cough or a click. Two in a row are a voice.
            if state.segment is None and n and state.voiced[n - 1]:
                state.segment = max(0, n - 1 - int(MARGIN / FRAME_SECONDS))

    def stop(self, reason: str) -> None:
        """The person pressed a button: finished, next question, or the room closes."""
        self.stopped = reason
        self._arrived.set()

    def _why(self) -> str | None:
        return self.stopped

    def forget(self) -> None:
        """Do not take what was heard until now for the beginning of an answer."""
        self._recent.clear()

    def close(self) -> None:
        """The last turn is an answer now. What is said from here on does not belong to it any more."""
        self._last = None

    # --- One turn ---------------------------------------------------------------------------------

    def _before(self) -> list[tuple[Sound, bool]]:
        """The end of what was heard before we listened. Whoever is talking already is heard from their first word."""
        recent = list(self._recent)
        start = max(0, len(recent) - 20)
        if self.talking:
            quiet = 0
            for n in reversed(range(len(recent))):
                quiet = 0 if recent[n][1] else quiet + 1
                if quiet == GAP:
                    return recent[min(n, start) :]
            start = 0
        return recent[start:]

    async def turn(self, longest: float, *, more: bool = False) -> Turn:
        """Listen until the person has finished, pressed the button, or said nothing at all.

        `more`: they had not finished when we thought so. Then it is still the same turn, with the pause in it.
        """
        state, self._last = self._last if more else None, None
        if state is None:
            state = _State()
            for frame, voiced in self._before():
                self._add(state, frame, voiced)
        self._state = state
        self.stopped = None
        self._recent.clear()
        live: asyncio.Task[None] | None = None
        live_at = 0
        verdict: asyncio.Task[float] | None = None
        wait = UNSURE_WAIT
        reason = "finished"
        try:
            while True:
                await self._arrived.wait()
                self._arrived.clear()
                now = len(state.frames)
                quiet = (now - 1 - state.last_voice) * FRAME_SECONDS if state.last_voice >= 0 else 0.0
                if stopped := self._why():
                    reason = stopped
                    break
                if state.segment is not None:
                    length = (now - state.segment) * FRAME_SECONDS
                    if quiet >= SEGMENT_PAUSE:
                        heard = state.last_voice + 1 + int(TAIL / FRAME_SECONDS)
                        sound = np.concatenate(state.frames[max(0, heard - 250) : heard])
                        verdict = asyncio.create_task(self.engine.finished(sound))
                        await self._close(state, state.last_voice + 1)
                        wait = self._wait(await verdict, state.words)
                    elif length > SEGMENT_MAX:
                        await self._close(state, self._calm(state))
                    elif (
                        (live is None or live.done())
                        and (now - live_at) * FRAME_SECONDS >= LIVE_EVERY
                        and length > 0.8
                        and quiet < 0.1  # perhaps the last word: the final version must not wait for this one
                    ):
                        live_at = now
                        live = asyncio.create_task(self._live(state, state.segment, now))
                elif not state.words and now * FRAME_SECONDS >= NOTHING and state.last_voice < 0:
                    reason = "silent"
                    break
                if state.words and state.segment is None and quiet >= wait * self.patience:
                    break
                if now * FRAME_SECONDS >= longest:
                    reason = "long"
                    break
            if state.segment is not None:
                await self._close(state, len(state.frames))
        finally:
            self._state = None
            for task in (live, verdict):
                if task is not None and not task.done():
                    task.cancel()
        if reason == "finished":
            self._last = state
        sound = np.concatenate(state.frames) if state.frames else np.zeros(0, np.float32)
        if state.words:  # the silence after the last word is not part of the answer
            sound = sound[: int((state.words[-1].end + 0.4) * RATE)]
        return Turn(sound, list(state.words), reason)

    @staticmethod
    def _wait(sure: float, words: list[Word]) -> float:
        """How long to stay silent, from how the voice ended and from the last word."""
        if sure >= 0.5:
            return SURE_WAIT
        last = words[-1].text.lower() if words else ""
        return LIKELY_WAIT if last.endswith((".", "?", "!")) and last.strip(".?!,") not in OPEN_ENDS else UNSURE_WAIT

    @staticmethod
    def _calm(state: _State) -> int:
        """The quietest place in the last four seconds of somebody who does not pause."""
        end = len(state.frames)
        first = max((state.segment or 0) + 60, end - int(4 / FRAME_SECONDS))
        return min(range(first, end), key=lambda i: float(np.abs(state.frames[i]).mean())) + 1

    async def _close(self, state: _State, end: int) -> None:
        """The words of a segment are final now."""
        assert state.segment is not None
        start = state.segment
        after_cut, state.cut = state.cut, end < len(state.frames) - 1 and any(state.voiced[end + 1 :])
        state.segment = end if state.cut else None  # the rest belongs to the next segment
        tail = min(len(state.frames), end + int(MARGIN / FRAME_SECONDS))
        sound = np.concatenate(state.frames[start:tail])
        words = [w.later(start * FRAME_SECONDS) for w in await self.engine.words(sound)]
        # The recogniser hears words in noise when there is next to no voice in it.
        if sum(state.voiced[start:tail]) * FRAME_SECONDS < 0.12 * len(words):
            words = []
        # Both segments contain the moment of the cut, so that no word is lost there. Each word counts once.
        if state.cut:
            words = [w for w in words if w.start < end * FRAME_SECONDS]
        if after_cut and state.words:
            words = [w for w in words if w.start + w.end > 2 * state.words[-1].end]
        if words:
            state.words += words
            await self.on_words(words, sound, start * FRAME_SECONDS)

    async def _live(self, state: _State, start: int, end: int) -> None:
        sound = np.concatenate(state.frames[start:end])
        words = [w.later(start * FRAME_SECONDS) for w in await self.engine.words(sound)]
        if words and state.segment == start:
            await self.on_live(words, sound, start * FRAME_SECONDS)
