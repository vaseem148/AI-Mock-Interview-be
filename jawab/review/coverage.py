"""Which points does an answer make, and with which words?

Two signals that are wrong in different ways are added up. The judge understands paraphrases but is
sometimes carried away; the list of usual words is blind but honest. The weights and the limit were
chosen on `evals/judge/dev.yaml` and measured on `evals/judge/heldout.yaml` (scripts/measure_judge.py).
"""

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from jawab.bank import Point
from jawab.speech.measures import is_filler

LONG = 32  # words; people who talk without a full stop still make separate statements
WORDS_WEIGHT = 3.0
LIMIT = 0.0


class Judge(Protocol):
    async def judge(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


@dataclass
class Stretch:
    """Some sentences in a row, as positions in the list of words (both ends included)."""

    first: int
    last: int
    text: str


@dataclass
class Cover:
    covered: bool
    score: float
    first: int = -1
    last: int = -1

    def dump(self) -> dict[str, Any]:
        return {"covered": self.covered, "score": round(self.score, 2), "from": self.first, "to": self.last}


def split(words: Sequence[str]) -> list[Stretch]:
    out: list[Stretch] = []
    start = 0
    for i, word in enumerate(words):
        ends = word.endswith((".", "?", "!"))
        joint = (
            i - start >= LONG and i + 1 < len(words) and words[i + 1].lower() in ("and", "so", "but", "then", "because")
        )
        if ends or joint or i == len(words) - 1:
            text = " ".join(w for w in words[start : i + 1] if not is_filler(w))
            if text:
                out.append(Stretch(start, i, text))
            start = i + 1
    return out


def windows(words: Sequence[str]) -> list[Stretch]:
    single = split(words)
    out = list(single)
    for size in (2, 3):
        for a in range(len(single) - size + 1):
            part = single[a : a + size]
            out.append(Stretch(part[0].first, part[-1].last, " ".join(s.text for s in part)))
    return out


def plain(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower().replace("’", "'")))


def _finder(words: list[str]) -> Callable[[str], int]:
    patterns = [re.compile(rf"\b{re.escape(p)}") for p in (plain(w) for w in words) if p]
    return lambda text: sum(1 for p in patterns if p.search(text))


def combine(probability: float, hits: int) -> float:
    p = min(max(probability, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p)) + WORDS_WEIGHT * min(hits, 2)


async def cover(judge: Judge, words: Sequence[str], points: Sequence[Point]) -> list[Cover]:
    """One verdict for each point, with the shortest stretch of the answer that supports it."""
    parts = windows(words)
    if not parts or not points:
        return [Cover(False, -9.0) for _ in points]
    values = await judge.judge([(s.text, p.claim) for p in points for s in parts])
    whole = plain(" ".join(words))
    out = []
    for n, point in enumerate(points):
        count = _finder(point.hear)
        own = values[n * len(parts) : (n + 1) * len(parts)]
        best = max(own)
        score = combine(best, count(whole))
        # The evidence: a stretch that is nearly as sure as the best one, short, with the expected words.
        at = max(range(len(parts)), key=lambda i: own[i] + 0.15 * min(2, count(plain(parts[i].text)))
                 - 0.004 * (parts[i].last - parts[i].first))  # fmt: skip
        out.append(Cover(score >= LIMIT, score, parts[at].first, parts[at].last))
    return out
