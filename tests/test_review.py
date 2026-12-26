from typing import Any

import pytest

from jawab.bank import Point, Question
from jawab.core.config import Settings
from jawab.review import coverage, report
from jawab.review.claude import Claude, locate
from jawab.review.habits import look
from jawab.speech.measures import Measures


def said(text: str, *, v: float = 0, step: float = 0.35) -> list[dict[str, Any]]:
    from jawab.speech.measures import is_filler

    return [
        {"t": t, "s": i * step, "e": i * step + 0.3, "v": v, "w": 1} | ({"f": 1} if is_filler(t) else {})
        for i, t in enumerate(text.split())
    ]


def kinds(text: str, *, story: bool = False, **m: Any) -> dict[str, Any]:
    words = said(text)
    measures = Measures(**({"seconds": len(words) * 0.35, "words": len(words), "pace": 140} | m))
    return {f.kind: f for f in look(words, measures, story=story)}


LONG = "We shipped the new search in march and forty people used it on the first day without any help from us at all because it was simple to find and quick to open for everybody there."


def test_a_clean_answer_has_no_findings() -> None:
    assert kinds(LONG) == {}


def test_fillers_are_underlined_where_they_are() -> None:
    found = kinds("Um, so " + LONG + " uh and um yes.")["filler"]
    assert found.title == "3 times “um” or “uh”"
    assert found.places[0] == [0, 0]


def test_like_is_only_padding_when_it_means_nothing() -> None:
    assert "padding" not in kinds(LONG + " It looks like that and I would like it and things like this are like that.")
    assert "padding" in kinds("It was like big and like slow and like we had like no time basically.")


@pytest.mark.parametrize(("pace", "kind"), [(210, "fast"), (80, "slow")])
def test_pace(pace: int, kind: str) -> None:
    assert kind in kinds(LONG, pace=pace)


def test_a_story_needs_an_i_and_a_number() -> None:
    text = "we had a problem and we looked at it and we fixed it and then we told everybody what we had done about it and our boss was happy with us in the end."
    found = kinds(text, story=True)
    assert {"we", "number"} <= found.keys()
    assert not {"we", "number"} & kinds(text).keys()


def test_the_end_of_a_sentence_that_fades() -> None:
    words = said("I think that this was the right way to do it. And then we changed the whole thing for the customer.")
    for i in (8, 9, 10, 18, 19, 20):
        if i < len(words):
            words[i]["v"] = -12
    assert "trail" in {f.kind for f in look(words, Measures(words=len(words), seconds=9, pace=140), story=False)}


def test_the_score_adds_up() -> None:
    points = [{"covered": True}, {"covered": True, "helped": True}, {"covered": False}, {"covered": False}]
    marks = report.score(points, [{"cost": 7.5}], 60)
    assert marks == {"total": 28 + 22, "content": 28, "delivery": 22}


def test_a_beautiful_voice_without_content_is_not_worth_thirty_points() -> None:
    assert report.score([{"covered": False}] * 4, [], 60)["total"] == 12
    assert report.score([{"covered": False}] * 4, [], 0)["total"] == 0


class Sure:
    def __init__(self, text: str) -> None:
        self.text = text

    async def judge(self, pairs: Any) -> list[float]:
        return [0.97 if self.text in text else 0.02 for text, _ in pairs]


async def test_the_evidence_is_the_shortest_stretch_that_proves_it() -> None:
    words = ["First", "I", "look", "around.", "Then", "I", "add", "an", "index.", "That", "is", "all", "I", "do."]
    [found] = await coverage.cover(Sure("add an index"), words, [Point("x", "The speaker adds an index.", [], "?")])
    assert found.covered
    assert " ".join(words[found.first : found.last + 1]) == "Then I add an index."


async def test_an_empty_answer_makes_no_point() -> None:
    [found] = await coverage.cover(Sure(""), [], [Point("x", "The speaker x.", [], "?")])
    assert not found.covered


def test_a_quote_that_nobody_said_is_not_evidence() -> None:
    words = ["I", "would,", "um,", "add", "an", "Index", "on", "it."]
    assert locate(words, "add an index") == (3, 5)
    assert locate(words, "add a cache") is None
    assert locate(words, "index") is None


QUESTION = Question(
    "q", "Topic", "How?", [Point("A", "The speaker a.", [], "?"), Point("B", "The speaker b.", [], "?")]
)


class Told(Claude):
    """Claude with a prepared answer."""

    def __init__(self, answer: dict[str, Any]) -> None:
        super().__init__(Settings(ai="off", _env_file=None))
        self.answer = answer

    async def _ask(self, *_: Any, **__: Any) -> dict[str, Any]:
        return self.answer


async def test_claude_cannot_invent_a_point() -> None:
    points = [
        {"number": 1, "made": True, "quote": "I did the thing"},
        {"number": 2, "made": True, "quote": "words that were never said"},
        {"number": 9, "made": True, "quote": "I did the thing"},
    ]
    found = await Told({"points": points, "note": "n", "better": "b"}).review(
        QUESTION, ["Well,", "I", "did", "the", "thing."]
    )
    assert found
    assert found["points"] == {0: (1, 4), 1: None}


async def test_a_second_question_that_is_a_speech_is_not_asked() -> None:
    assert await Told({"question": "word " * 60}).probe(QUESTION, "x", QUESTION.points[0]) is None
    assert await Told({"question": "What did that cost you?"}).probe(QUESTION, "x", QUESTION.points[0])
