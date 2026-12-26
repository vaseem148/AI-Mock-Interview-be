"""An engine that hears exactly what a test says to it.

Every word is a short block of sound whose height is the number of the word. It survives 16 bit and the
network, so the tests go the same way as a real voice: samples in, words out.
"""

import asyncio
from collections.abc import Callable, Sequence

import numpy as np

from jawab.speech.engine import Word
from jawab.speech.turns import RATE, Sound

WORD, SPACE = int(0.24 * RATE), int(0.06 * RATE)
BASE, STEP = 0.1, 0.001


def silence(seconds: float) -> Sound:
    return np.zeros(int(seconds * RATE), np.float32)


class FakeEngine:
    ready = True
    state = "ready"

    def __init__(self) -> None:
        self.known: list[str] = []
        self.spoken: list[str] = []
        self.true: dict[str, str] = {}  # claim: the words that prove it
        self.slow = 0.0  # seconds that the judge needs

    async def prepare(self) -> None: ...

    def voice(self, text: str) -> Sound:
        parts = [silence(0)]
        for word in text.split():
            if word not in self.known:
                self.known.append(word)
            parts += [np.full(WORD, BASE + self.known.index(word) * STEP, np.float32), np.zeros(SPACE, np.float32)]
        return np.concatenate(parts)

    def listen(self) -> Callable[[Sound], float]:
        return lambda frame: float(np.abs(frame).mean() > 0.04)

    async def words(self, sound: Sound) -> list[Word]:
        loud = np.concatenate([[False], sound > BASE / 2, [False]])
        edges = np.flatnonzero(loud[1:] != loud[:-1])
        found = []
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            if b - a > WORD / 2:
                n = round((float(np.median(sound[a:b])) - BASE) / STEP)
                found.append(Word(self.known[n], a / RATE, b / RATE))
        return found

    async def finished(self, sound: Sound) -> float:
        words = await self.words(sound)
        return 0.95 if words and words[-1].text.endswith((".", "?")) else 0.05

    async def speak(self, text: str, voice: int, speed: float = 1.0) -> Sound:
        self.spoken.append(text)
        return np.full(4800, 0.2, np.float32)

    async def judge(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        await asyncio.sleep(self.slow)
        return [0.99 if self.true.get(claim, "\0") in text else 0.01 for text, claim in pairs]
