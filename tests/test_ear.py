import asyncio
from typing import Any

import numpy as np
import pytest
from fakes import FakeEngine, silence

from jawab.room.ear import LIKELY_WAIT, SEGMENT_MAX, SURE_WAIT, UNSURE_WAIT, Ear, Turn
from jawab.speech.engine import Word
from jawab.speech.turns import RATE


def an_ear(engine: FakeEngine) -> Ear:
    async def ignore(*_: Any) -> None: ...

    return Ear(engine, on_words=ignore, on_live=ignore, on_barge=lambda: None)


async def say(ear: Ear, engine: FakeEngine, *said: str | float) -> None:
    """At the speed at which the ear can follow. A number is a silence in seconds."""
    sound = np.concatenate([engine.voice(s) if isinstance(s, str) else silence(s) for s in said])
    for at in range(0, len(sound), 1600):
        ear.hear(sound[at : at + 1600])
        for _ in range(8):
            await asyncio.sleep(0)


async def listen(engine: FakeEngine, *said: str | float) -> Turn:
    ear = an_ear(engine)
    turn = asyncio.create_task(ear.turn(200))
    await say(ear, engine, *said)
    return await asyncio.wait_for(turn, 5)


async def test_somebody_who_never_pauses_says_every_word_once() -> None:
    long = " ".join(f"word{n}" for n in range(110)) + " done."
    turn = await listen(FakeEngine(), 0.4, long, 6.0)
    assert len(turn.sound) / RATE > 2 * SEGMENT_MAX
    assert turn.text == long


async def test_a_pause_inside_a_sentence_is_part_of_the_turn() -> None:
    turn = await listen(FakeEngine(), 0.4, "We measured it and", 2.5, "it was the disk.", 6.0)
    assert turn.text == "We measured it and it was the disk."
    assert turn.reason == "finished"


async def test_going_on_after_the_end_is_still_the_same_turn() -> None:
    engine = FakeEngine()
    ear = an_ear(engine)
    turn = asyncio.create_task(ear.turn(200))
    await say(ear, engine, 0.4, "We measured it.", 1.5)
    first = await asyncio.wait_for(turn, 5)
    await say(ear, engine, "And then")
    assert ear.talking
    turn = asyncio.create_task(ear.turn(200, more=True))
    await say(ear, engine, "we fixed it.", 3.0)
    whole = await asyncio.wait_for(turn, 5)
    assert first.text == "We measured it."
    assert whole.text == "We measured it. And then we fixed it."
    assert 1.4 < whole.words[3].start - whole.words[2].end < 1.7, "the pause is part of it"


async def test_somebody_who_talks_already_is_heard_from_the_first_word() -> None:
    engine = FakeEngine()
    ear = an_ear(engine)
    await say(ear, engine, "Hm.", 1.0, "Sorry, before you go on, there is")
    turn = asyncio.create_task(ear.turn(200))
    await say(ear, engine, "one more thing.", 3.0)
    heard = await asyncio.wait_for(turn, 5)
    assert heard.text == "Sorry, before you go on, there is one more thing."


@pytest.mark.parametrize(
    ("sure", "last", "wait"),
    [
        (0.9, "days.", SURE_WAIT),
        (0.1, "days.", LIKELY_WAIT),
        (0.1, "So.", UNSURE_WAIT),
        (0.1, "um,", UNSURE_WAIT),
        (0.1, "table", UNSURE_WAIT),
    ],
)
def test_silence_after_the_last_word(sure: float, last: str, wait: float) -> None:
    assert Ear._wait(sure, [Word(last, 0, 1)]) == wait
