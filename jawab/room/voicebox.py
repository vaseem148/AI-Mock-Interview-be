"""What the interviewers say, as sound. Lines from the question bank are spoken once and kept on disk."""

import asyncio
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jawab.bank import INTERVIEWERS, Interviewer
from jawab.speech.engine import VOICE_RATE, Engine
from jawab.speech.sound import from_pcm, mouth, to_pcm
from jawab.speech.turns import Sound

ODD = {"SQL": "sequel", "CV": "C V", "/": " or "}


@dataclass
class Line:
    text: str
    pcm: bytes  # 24 kHz, 16 bit
    mouth: list[int]

    @property
    def seconds(self) -> float:
        return len(self.pcm) / 2 / VOICE_RATE


def spoken(text: str) -> str:
    for written, said in ODD.items():
        text = re.sub(rf"(?<!\w){re.escape(written)}(?!\w)" if written.isalpha() else re.escape(written), said, text)
    return re.sub(r"[“”\"\[\]]", "", text)


def trim(sound: Sound) -> Sound:
    """Without the silence around it, so that the pauses are ours."""
    loud = np.flatnonzero(np.abs(sound) > 0.01)
    if not len(loud):
        return sound
    return sound[max(0, loud[0] - 600) : loud[-1] + 2400]


SMALL_LINES = ("Of course.", "Sure.", "Take your time.", "Take your time. You can also ask me to repeat the question.")


class VoiceBox:
    def __init__(self, engine: Engine, folder: Path | None) -> None:
        self.engine = engine
        self.folder = folder
        self._busy: dict[str, asyncio.Task[Line]] = {}

    async def warm_up(self) -> None:
        """Speak the lines that come in every interview before somebody waits for them."""
        while not self.engine.ready:  # noqa: ASYNC110 - the engine loads in a thread and has no event
            await asyncio.sleep(0.5)
        for who in INTERVIEWERS:
            for text in (*who.heard, who.hello, who.bye, *SMALL_LINES):
                await self.line(text, who)

    async def line(self, text: str, who: Interviewer, *, keep: bool = True) -> Line:
        """The same line that is asked for twice at the same time is made once."""
        key = hashlib.sha256(f"2|{who.voice}|{who.pace}|{text}".encode()).hexdigest()[:32]
        task = self._busy.get(key)
        if task is None:
            task = self._busy[key] = asyncio.create_task(self._make(key, text, who, keep))
            task.add_done_callback(lambda _: self._busy.pop(key, None))
        return await asyncio.shield(task)

    async def _make(self, key: str, text: str, who: Interviewer, keep: bool) -> Line:
        file = self.folder / f"{key}.pcm" if self.folder and keep else None
        if file is not None and file.exists():
            pcm = await asyncio.to_thread(file.read_bytes)
        else:
            sound = trim(await self.engine.speak(spoken(text), who.voice, who.pace))
            sound = sound * min(4.0, 0.7 / (float(np.abs(sound).max(initial=0)) or 1.0))
            pcm = to_pcm(sound)
            if file is not None:
                await asyncio.to_thread(self._store, file, pcm)
        return Line(text, pcm, mouth(from_pcm(pcm), VOICE_RATE))

    @staticmethod
    def _store(file: Path, pcm: bytes) -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        part.write_bytes(pcm)
        part.replace(file)
