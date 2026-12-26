"""The question bank: YAML files that people can read and correct, and the four interviewers."""

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Literal

import yaml

from jawab.core.config import ROOT

Kind = Literal["topic", "story", "paper"]


@dataclass
class Point:
    say: str  # how the report names it
    claim: str  # what the judge looks for
    hear: list[str]  # words that usually come with it
    probe: str  # what the interviewer asks when it is missing


@dataclass
class Question:
    id: str
    topic: str
    ask: str
    points: list[Point]
    kind: Kind = "topic"
    level: int = 1
    skill: str = ""
    strong: str = ""
    source: str = ""  # the line of a CV or an advertisement that it is about

    def dump(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def load(data: dict[str, Any]) -> "Question":
        return Question(**{**data, "points": [Point(**p) for p in data["points"]]})


@dataclass(frozen=True)
class Track:
    id: str
    name: str
    line: str


TRACKS = [
    Track("backend", "Backend developer", "Databases, APIs, queues, and the night the service was down"),
    Track("frontend", "Frontend developer", "Slow pages, state, accessibility, and forms people finish"),
    Track("data", "Data analyst", "SQL, experiments, and explaining a number to somebody who hates numbers"),
    Track("product", "Product manager", "What to build, what not to, and how you would know"),
    Track("first", "First job", "Why you, why us, and what you learned outside of a job"),
]


@dataclass(frozen=True)
class Interviewer:
    id: str
    name: str
    role: str
    line: str
    voice: int
    pace: float = 1.0
    patience: float = 1.0  # how long they wait before they think that you have finished
    probes: int = 1  # how often they ask again
    hello: str = ""
    heard: tuple[str, ...] = field(default=())
    bye: str = ""


INTERVIEWERS = [
    Interviewer(
        "meera", "Meera", "Engineering manager", "Warm, waits for you, and always asks what you did yourself.",
        voice=0, patience=1.25,
        hello="Hi, I'm Meera. Good to have you here. Take your time with the answers, I don't mind a pause.",
        heard=("Okay, thank you.", "Mm-hm, I see.", "Right, thanks.", "Good, thank you."),
        bye="That was my last question. Thank you, I enjoyed listening. Your report will be ready in a moment.",
    ),
    Interviewer(
        "daniel", "Daniel", "Staff engineer", "Sceptical, wants numbers, and asks a second time.",
        voice=8, pace=1.05, patience=0.9, probes=2,
        hello="Hello, I'm Daniel. I'll ask short questions, and I'll ask again when something is missing. Let's begin.",
        heard=("Okay.", "Hm. Alright.", "Got it.", "Right."),
        bye="Okay, we're done. Thanks for your time. Look at the report, the numbers are in there.",
    ),
    Interviewer(
        "lena", "Lena", "Product lead", "Quick and curious. Loses interest when an answer has no point.",
        voice=2, pace=1.08,
        hello="Hey, I'm Lena. I like short answers with one good example. Ready? Here we go.",
        heard=("Oh, interesting.", "Okay, cool.", "Got you.", "Ah, okay."),
        bye="And that's it. Thank you. Go and have a look at your report.",
    ),
    Interviewer(
        "yusuf", "Yusuf", "Head of people", "Calm. Has heard every rehearsed sentence, and notices them.",
        voice=6, pace=0.97, patience=1.15,
        hello="Good day, my name is Yusuf. I would like to get to know you a little. Please speak as you normally would.",
        heard=("Thank you.", "I understand.", "I see, thank you.", "Alright."),
        bye="Thank you very much. That was all from my side. Your report is on its way.",
    ),
]  # fmt: skip


def interviewer(name: str) -> Interviewer:
    return next((i for i in INTERVIEWERS if i.id == name), INTERVIEWERS[0])


def read_point(raw: dict[str, Any]) -> Point:
    hear = raw.get("hear", "")
    words = hear.split(",") if isinstance(hear, str) else hear
    return Point(raw["say"].strip(), raw["claim"].strip(), [str(w).strip().lower() for w in words if str(w).strip()],
                 raw["probe"].strip())  # fmt: skip


@lru_cache(maxsize=1)
def bank() -> dict[str, list[Question]]:
    """Questions by file name: one list for each track, and "stories" for all of them."""
    out: dict[str, list[Question]] = {}
    for file in sorted((ROOT / "bank").glob("*.yaml")):
        kind: Kind = "story" if file.stem == "stories" else "topic"
        out[file.stem] = [
            Question(
                id=raw["id"], topic=raw["topic"], ask=" ".join(raw["ask"].split()), level=raw.get("level", 1),
                points=[read_point(p) for p in raw["points"]], kind=raw.get("kind", kind), skill=raw.get("skill", ""),
                strong=" ".join(raw.get("strong", "").split()),
            )
            for raw in yaml.safe_load(file.read_text(encoding="utf-8"))
        ]  # fmt: skip
    return out


def find(question_id: str) -> Question | None:
    return next((q for group in bank().values() for q in group if q.id == question_id), None)
