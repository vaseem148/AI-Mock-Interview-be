"""From answers to a report: the score, what it is made of, and what to practise next.

An answer has 100 points. 70 are for what was said: each expected point counts the same, and one that
only came after a second question counts 60 %. 30 are for how it was said, minus the cost of each habit.
There is nothing hidden in the number, and the report shows the sum.

A question that somebody from outside has asked in between has no expected points, and so it has no score.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

CONTENT, DELIVERY = 70, 30
HELPED = 0.6


def score(points: Sequence[dict[str, Any]], findings: Sequence[dict[str, Any]], words: int) -> dict[str, int | None]:
    if not points:
        return {"total": None, "content": None, "delivery": None}
    if words == 0:
        return {"total": 0, "content": 0, "delivery": 0}
    reached = sum(HELPED if p.get("helped") else 1.0 for p in points if p["covered"])
    content = round(CONTENT * reached / len(points))
    # Somebody who says "I don't know" in a beautiful voice has not answered well.
    room = DELIVERY if content >= 20 else DELIVERY * (0.4 + 0.03 * content)
    delivery = max(0, round(room - sum(f["cost"] for f in findings)))
    return {"total": content + delivery, "content": content, "delivery": delivery}


@dataclass
class Spot:
    """A weak spot: something to do again until it works."""

    kind: str  # "points" or the kind of a habit
    title: str
    detail: str
    answer: int  # index of the answer that it is about
    points: list[int]
    worth: float


HABIT_TITLES = {
    "filler": "Fewer “um” and “uh”",
    "padding": "Without “like” and “basically”",
    "fast": "Slower",
    "slow": "A little faster",
    "silence": "No long silences",
    "hedge": "Say it without “kind of”",
    "restart": "Start each sentence once",
    "trail": "Keep your voice up at the end",
    "long": "Under two minutes",
    "short": "Say more than one sentence",
    "we": "Say “I” when it was you",
    "number": "Bring one number",
}


def spots(answers: Sequence[dict[str, Any]], most: int = 6) -> list[Spot]:
    found: list[Spot] = []
    habits: dict[str, list[tuple[float, int, dict[str, Any]]]] = defaultdict(list)
    for i, a in enumerate(answers):
        missing = [n for n, p in enumerate(a["points"]) if not p["covered"] or p.get("helped")]
        if missing:
            worth = (
                CONTENT / max(1, len(a["points"])) * sum(1 if not a["points"][n]["covered"] else 0.4 for n in missing)
            )
            found.append(Spot("points", a["question"]["ask"], a["points"][missing[0]]["say"], i, missing, worth))
        for f in a["findings"]:
            habits[f["kind"]].append((f["cost"], i, f))
    for kind, seen in habits.items():
        cost, i, f = max(seen, key=lambda s: s[0])
        found.append(
            Spot(kind, HABIT_TITLES[kind], f"{f['title']}. {f['detail']}", i, [], sum(s[0] for s in seen) + cost)
        )
    content = sorted((s for s in found if s.kind == "points"), key=lambda s: -s.worth)
    voice = sorted((s for s in found if s.kind != "points"), key=lambda s: -s.worth)
    return (content[: most - min(2, len(voice))] + voice[:2])[:most]


def summary(answers: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The top of the report."""
    said = [a for a in answers if a["measures"]["words"]]
    if not said:
        return {
            "score": 0, "content": 0, "delivery": 0, "best": None, "headline": "There was nothing to hear.",
            "text": "No answer was recorded. Check the microphone on the sound page and try once more.",
        }  # fmt: skip
    marked = [i for i, a in enumerate(answers) if a["points"]]
    if not marked:
        return {
            "score": None, "content": None, "delivery": None, "best": None, "headline": "A free conversation.",
            "text": "All questions were asked by a person, and nobody has written down what belongs into the answers. "
                    "So there is no score, but every word is here.",
        }  # fmt: skip
    total, content, delivery = (
        round(sum(answers[i]["score"][part] for i in marked) / len(marked)) for part in ("total", "content", "delivery")
    )
    best = max(marked, key=lambda i: answers[i]["score"]["total"])
    points = [p for a in answers for p in a["points"]]
    alone = sum(p["covered"] and not p.get("helped") for p in points)
    helped = sum(bool(p.get("helped")) for p in points)
    c, d = content / CONTENT, delivery / DELIVERY
    if c >= 0.75 and d >= 0.75:
        headline = "You would be through to the next round."
    elif c >= 0.75:
        headline = "The content is there. Your voice does not trust it yet."
    elif c >= 0.45 and helped >= max(2, alone * 0.4):
        headline = "You know more than you say at first."
    elif c >= 0.45 and d >= 0.75:
        headline = "Good to listen to, with holes in it."
    elif c >= 0.45:
        headline = "Half of it is already there."
    elif d >= 0.7:
        headline = "It sounds good. It does not say enough yet."
    else:
        headline = "This one was hard. That is what practice is for."
    text = f"You made {alone} of {len(points)} points on your own"
    text += f", and {helped} more after a second question." if helped else "."
    if len(marked) > 1:
        text += f" Your best answer was number {best + 1}."
    return {"score": total, "content": content, "delivery": delivery, "best": best, "headline": headline, "text": text}


# The days until the same spot comes back after each good retake. After the last one it is closed.
STEPS = [2, 6, 16]
