"""What people do without noticing: things that can be counted in the words and in the voice.

A habit is only reported when it is there often enough to be heard by somebody else. Every finding
points at words, so that the report can underline them and play them.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from jawab.speech.measures import Measures, bare

LONG_SILENCE = 3.0
FAST, SLOW = 185, 95  # words a minute while speaking
TOO_LONG = 150.0
TOO_SHORT = 30  # words

HEDGES = ["i guess", "kind of", "sort of", "or something", "or whatever", "i'm not sure but", "maybe like", "probably maybe",
          "i think maybe", "hopefully", "more or less", "stuff like that", "and stuff", "something like that"]  # fmt: skip
PADDING = ["like", "you know", "basically", "actually", "literally", "honestly", "i mean"]
_LIKE_IS_FINE = {"would", "i'd", "you'd", "they'd", "we'd", "looks", "look", "looked", "feels", "sounds", "something", "things",
                 "is", "was", "are", "didn't", "don't", "not", "people", "also", "really", "more", "exactly", "to"}  # fmt: skip
_NUMBER = re.compile(
    r"\d|^(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|"
    r"ninety|hundred|thousand|million|billion|percent|half|twice|third|quarter|doubled|halved|dozen)s?$"
)
_WE = {"we", "we're", "we've", "we'd", "our", "us"}
_I = {"i", "i'm", "i've", "i'd", "i'll", "my", "me", "myself"}


@dataclass
class Finding:
    kind: str
    title: str
    detail: str
    cost: float  # points taken from the 30 for delivery
    places: list[list[int]] = field(default_factory=list)  # [first word, last word]

    def dump(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "title": self.title,
            "detail": self.detail,
            "cost": round(self.cost, 1),
            "places": self.places,
        }


def has_number(words: Sequence[str]) -> bool:
    return any(_NUMBER.search(bare(w)) for w in words)


def phrases(tokens: Sequence[str], wanted: Sequence[str]) -> list[list[int]]:
    found = []
    for phrase in wanted:
        parts = phrase.split()
        for i in range(len(tokens) - len(parts) + 1):
            if list(tokens[i : i + len(parts)]) == parts:
                if phrase == "like" and (i == 0 or tokens[i - 1] in _LIKE_IS_FINE):
                    continue
                found.append([i, i + len(parts) - 1])
    return sorted(found)


def restarts(tokens: Sequence[str]) -> list[list[int]]:
    """ "so so so" and "let us let us": a word or two that is said again right away."""
    out: list[list[int]] = []
    i = 0
    while i < len(tokens) - 1:
        for size in (2, 1):
            a, b = tokens[i : i + size], tokens[i + size : i + 2 * size]
            if (
                len(b) == size
                and list(a) == list(b)
                and any(len(t) > 0 for t in a)
                and a[0] not in ("very", "really", "no", "bye")
            ):
                out.append([i, i + 2 * size - 1])
                i += 2 * size - 1
                break
        i += 1
    return out


def look(words: Sequence[dict[str, Any]], m: Measures, *, story: bool) -> list[Finding]:
    """The findings of one answer. `words` come from `measure`."""
    if not words:
        return []
    tokens = [bare(w["t"]) for w in words]
    minutes = max(m.seconds, 8) / 60
    out: list[Finding] = []

    fillers = [[i, i] for i, w in enumerate(words) if w.get("f")]
    if len(fillers) >= 3 and len(fillers) / minutes > 4:
        rate = len(fillers) / minutes
        out.append(Finding("filler", f"{len(fillers)} times “um” or “uh”",
                           f"That is one every {60 / rate:.0f} seconds. A silent breath sounds surer than any filler.",
                           min(8, rate * 0.6), fillers))  # fmt: skip
    padding = phrases(tokens, PADDING)
    if len(padding) >= 4 and len(padding) / minutes > 4:
        said = max(PADDING, key=lambda p: len(phrases(tokens, [p])))
        out.append(Finding("padding", f"“{said}” and its friends, {len(padding)} times",
                           "They carry no meaning, and after the fifth one people start to count.", min(5, len(padding) * 0.5), padding))  # fmt: skip
    if m.pace > FAST:
        out.append(Finding("fast", f"{m.pace} words a minute",
                           "Above 185 it is hard to follow somebody you have just met. Put a full stop where you would put a comma.",
                           min(7, (m.pace - FAST) / 8 + 2)))  # fmt: skip
    elif 0 < m.pace < SLOW:
        out.append(
            Finding("slow", f"{m.pace} words a minute", "It sounds as if you were reading it from somewhere.", 3)
        )
    silences = [[at, length] for at, length in m.pauses if length >= LONG_SILENCE]
    if silences:
        places = []
        for at, _ in silences:
            i = max((k for k, w in enumerate(words) if w["e"] <= at + 0.05), default=0)
            places.append([i, min(i + 1, len(words) - 1)])
        longest = max(length for _, length in silences)
        out.append(Finding("silence", f"{longest:.0f} seconds of silence in the middle",
                           "Thinking is fine. Say that you do it: “Let me think for a second.”", min(5, 1.5 * len(silences)), places))  # fmt: skip
    hedges = phrases(tokens, HEDGES)
    if len(hedges) >= 2:
        out.append(Finding("hedge", f"{len(hedges)} times you took back what you had just said",
                           "“Kind of” and “I guess” make true things sound like guesses.", min(5, 1.2 * len(hedges)), hedges))  # fmt: skip
    again = restarts(tokens)
    if len(again) >= 3:
        out.append(Finding("restart", f"{len(again)} sentences started twice",
                           "Decide on the first word before you begin. The rest comes by itself.", min(4, 0.8 * len(again)), again))  # fmt: skip
    trailing = _trailing(words)
    if len(trailing) >= 2:
        out.append(Finding("trail", f"{len(trailing)} sentences that fade away",
                           "The last words are the ones people remember, and yours got quiet.", min(4, 1.3 * len(trailing)), trailing))  # fmt: skip
    if m.seconds > TOO_LONG:
        at = next((i for i, w in enumerate(words) if w["s"] - words[0]["s"] > 120), len(words) - 1)
        out.append(Finding("long", f"{int(m.seconds // 60)} minutes and {int(m.seconds % 60)} seconds",
                           "After two minutes people stop listening and wait for the end.", 5, [[at, len(words) - 1]]))  # fmt: skip
    if m.words < TOO_SHORT:
        out.append(Finding("short", f"Only {m.words} words", "The interviewer has to pull the rest out of you.", 4))
    if story:
        we, i = [k for k, t in enumerate(tokens) if t in _WE], sum(t in _I for t in tokens)
        if len(we) >= 5 and len(we) > 1.5 * i:
            out.append(Finding("we", f"“we” {len(we)} times, “I” {i} times",
                               "They want to hire you, not your old team. Say which part was yours.", 4, [[k, k] for k in we]))  # fmt: skip
        if m.words >= TOO_SHORT and not has_number(tokens):
            out.append(Finding("number", "Not a single number",
                               "How many, how long, how much? One number makes the whole story believable.", 3))  # fmt: skip
    return out


def _trailing(words: Sequence[dict[str, Any]]) -> list[list[int]]:
    out, start = [], 0
    for i, word in enumerate(words):
        if word["t"].endswith((".", "?", "!")) or i == len(words) - 1:
            if i - start >= 7:
                head = sorted(w["v"] for w in words[start : i - 2])
                end = [w["v"] for w in words[i - 2 : i + 1]]
                if sum(end) / 3 < head[len(head) // 2] - 8 and max(end) < -5:
                    out.append([i - 2, i])
            start = i + 1
    return out
