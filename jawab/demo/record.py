"""Records the sample interviews that every guest finds: `uv run python -m jawab.demo.record [number ...] [crowd]`

The candidates are synthetic voices. Everything after the voice is real: the recogniser writes the words
down, the judge looks for the points, and the report comes from the same code as everybody else's.
" .. " in a text is a pause of about a second. With numbers, only these interviews are recorded again,
and with "crowd" the four candidates of the sample group.
"""

import asyncio
import gzip
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from jawab import answers
from jawab.bank import find
from jawab.core.config import ROOT, Settings
from jawab.core.ratelimit import RateLimiter
from jawab.demo.clone import FOLDER, sample
from jawab.review import report
from jawab.review.claude import Claude
from jawab.room.voicebox import trim
from jawab.services import Services
from jawab.speech.engine import VOICE_RATE, LocalEngine, Word
from jawab.speech.measures import measure
from jawab.speech.sound import Sound, resample, to_mp3

VOICE = 7
# How fast the voice speaks, and how much longer the sound is made afterwards. In one breath it stumbles,
# which is right for the first interview. Sentence by sentence it is sure of itself.
NERVOUS, CALM = (0.8, 1.0), (0.85, 1.25)

INTERVIEWS: list[dict[str, Any]] = [
    {
        "days_ago": 9, "voice": NERVOUS, "track": "backend", "title": "Backend developer", "interviewer": "daniel",
        "answers": [
            ("st-intro", ["Yeah, so, um, I'm Arjun, I'm a backend developer. .. I, uh, I work with Python, and, um, databases, and, like, APIs. .. And now I'm looking for something new."]),
            ("be-slow-query", ["So, um, eight seconds, that's, uh, that's really slow. .. I would, um, add an index on the column. .. And I think, uh, then it's faster, I guess.",
                               "Um, you can, uh, look at the query plan, with explain. .. It shows you if it, um, reads the whole table."]),
            ("st-failure", ["We had a big outage once, it was, um, on a Friday, and we were all very stressed. We had a lot of, uh, angry customers for, like, half a day. .. We worked until night and we fixed it, and we were really happy when it was over.",
                            "Uh, so, I had changed the configuration, and I did not, um, test it. So yes, it was my mistake."]),
            ("be-cache", ["I would use Redis for that, um, because it's very fast. .. We used it, uh, in my last project, and it was, um, kind of good. .. It keeps everything in memory, and stuff like that.",
                          "Oh, right. The price would be, um, old, until the entry expires. So you need a, uh, short time to live."]),
        ],
    },
    {
        "days_ago": 2, "voice": CALM, "track": "backend", "title": "Backend developer", "interviewer": "meera",
        "answers": [
            ("st-intro", ["Hello, and thanks for having me. I'm a backend developer. For two years I have looked after the orders of an online shop. Last winter I cut the time for the checkout from four seconds to one. Now I'm looking for a team where I can learn how that works with a hundred times more orders."]),
            ("be-idempotent", ["The app sends an idempotency key with the payment, and the same key again when it tries a second time. The database has a unique constraint on that key, so it refuses the second payment, even if both arrive at the same moment. .. And the second request gets the stored answer of the first one.",
                               "Then I don't know if the money has moved. So I keep the payment as pending, and a job asks the bank for the status every minute, until I know it."]),
            ("st-conflict", ["Last spring my manager wanted to launch on a Friday, and I thought it was too risky, because two bugs were still open. He was worried about the customer, who had waited for three weeks already. .. So I asked him for ten minutes, and I showed him both bugs on my screen. I suggested that we launch the half without the bugs on Friday, and the rest on Monday. In the end he agreed, and nobody had to work on the weekend."]),
            ("be-race", ["Both requests see a free seat, before one of them has written anything. So I let the database decide, with one update that only works if the seat is still free. Then I look at how many rows have changed. One person gets the seat. And the other one, um, gets a message that it is already taken.",
                         "I would reserve the seat for five minutes, with a time when it expires. If the customer doesn't pay until then, it is free again."]),
        ],
    },
    {
        "days_ago": 1, "voice": CALM, "track": "backend", "title": "Backend developer", "interviewer": "daniel", "again": 0,
        "answers": [
            ("be-slow-query", ["First I look at the query plan with explain analyze, because I want to see where the time goes. If it reads the whole table, I add an index on the customer and the date, because the query filters by those two. .. An index is not free. Every insert gets a little slower, so I check how often we write to that table. .. Then I return fewer rows, with pagination: only the fifty that the page shows. And at the end I measure again. In my last project it went from eight seconds to forty milliseconds."]),
        ],
    },
]  # fmt: skip

# They answer the same two questions in the sample group. The first one is Arjun, with the first two answers from above.
SORRY = "Sorry, I'm a recording, and I only know these two answers. Open the link in a second window, and answer that one yourself."
CROWD: list[dict[str, Any]] = [
    {
        "name": "Sofia", "person": 1, "voice": CALM,
        "answers": [
            ("st-intro", ["Hello, I'm Sofia. I'm a backend developer, and for three years I have worked on the payments of a travel company. I built a job there that finds double payments every night, and it has saved us a lot of angry calls. I'm here because I would like to work in a bigger team."]),
            ("be-slow-query", ["I would start with explain, to see whether the database reads the whole table. Most of the time an index is missing. So I add one on the column that the query filters by. .. And then I run the same query again and compare the two times.",
                               "Um, every insert has to update the index as well, so writing gets a bit slower."]),
        ],
    },
    {
        "name": "Ben", "person": 9, "voice": NERVOUS,
        "answers": [
            ("st-intro", ["Um, hi. I'm Ben. I, uh, I did a course for developers, and, um, I like computers, kind of.",
                          "Um, a website for the, uh, football club of my brother. It shows the, um, the next games."]),
            ("be-slow-query", ["Uh, eight seconds. Maybe the server is too small, I guess. .. So I would, um, get a bigger one. And, like, maybe restart it?",
                               "Um, I don't know. .. Maybe in the, uh, in the logs?"]),
        ],
    },
    {
        "name": "Amira", "person": 3, "voice": CALM,
        "answers": [
            ("st-intro", ["Hi, I'm Amira. I'm a backend engineer. Last year I moved the catalogue of a library to a new database, four million books, while people were using it, and nobody noticed. I'm looking for a team that cares about things like that."]),
            ("be-slow-query", ["I don't change anything before I have seen the query plan, so I run explain analyze. If it scans the whole table, I add an index on the column that we filter by, together with the one we sort by. .. That index makes every insert a little slower, so I check how much we write. .. Then I return fewer rows, with pagination, because nobody reads a million of them. And at the end I measure the query again, and I set an alert, so that I hear it first when it gets slow."]),
        ],
    },
]  # fmt: skip


def longer(sound: Sound, factor: float, size: int = 1200) -> Sound:
    """The same voice at the same pitch, but slower: overlapping pieces, each cut where it fits the one before."""
    hop, reach = size // 2, 300
    window = np.hanning(size).astype(np.float32)
    padded = np.pad(sound, (0, size * 3))
    count = int(len(sound) * factor / hop)
    out = np.zeros(count * hop + size, np.float32)
    at = 0
    for k in range(count):
        if k:
            near = max(0, int(k * hop / factor) - reach)
            part = padded[near : near + 2 * reach + size]
            at = near + int(np.correlate(part, padded[at + hop : at + hop + size], "valid").argmax())
        out[k * hop : k * hop + size] += padded[at : at + size] * window
    return out


async def said(
    engine: LocalEngine, text: str, voice: tuple[float, float], who: int = VOICE
) -> tuple[Sound, list[Word]]:
    speed, factor = voice
    noise = np.random.default_rng(4)

    def quiet(length: int) -> Sound:
        return noise.normal(0, 0.0007, length).astype(np.float32)

    parts, words = [quiet(9000)], list[Word]()
    for n, piece in enumerate(text.split(" .. ")):
        if n:
            parts.append(quiet(13_000 + 2500 * (n % 3)))
        for k, sentence in enumerate([piece] if factor == 1 else re.split(r"(?<=[.?!]) ", piece)):
            if k:
                parts.append(quiet(5200 + 900 * (k % 3)))
            sound = trim(await engine.speak(sentence, who, speed))
            sound = resample(sound if factor == 1 else longer(sound, factor), VOICE_RATE, 16_000)
            start = sum(map(len, parts)) / 16_000
            words += [w.later(start) for w in await engine.words(sound)]
            parts.append(sound)
    return np.concatenate(parts), words


async def rows_of(
    services: Services, engine: LocalEngine, interview: dict[str, Any], name: str
) -> list[dict[str, Any]]:
    """Speak the answers of one interview, and judge them as if somebody had given them."""
    rows: list[dict[str, Any]] = []
    for no, (asked, texts) in enumerate(interview["answers"]):
        question = find(asked)
        assert question is not None
        turns: list[dict[str, Any]] = []
        ask = question.ask
        for text in texts:
            sound, words = await said(engine, text, interview["voice"], interview.get("person", VOICE))
            m, typed = measure(sound, words)
            file = f"{name}-{no}-{len(turns)}.mp3"
            (FOLDER / "audio" / file).write_bytes(to_mp3(sound))
            turns.append({"ask": ask, "words": typed, "measures": asdict(m), "audio": file, "typed": False})
            points = await answers.judge(services, question, turns)
            ask = next((p.probe for p, found in zip(question.points, points, strict=True) if not found["covered"]), "")
        found = answers.findings(question, turns)
        measures = answers.total(turns)
        score = report.score(points, found, measures["words"])
        rows.append({
            "no": no, "question": question.dump(), "turns": turns, "points": points, "findings": found,
            "measures": measures, "score": score,
        })  # fmt: skip
        print(
            f"{name}-{no} {asked:14s} {score}",
            [f["title"] for f in found],
            [p["covered"] + p["helped"] for p in points],
        )
        print("     ", [t["ask"][:70] for t in turns[1:]], " ".join(answers.together(turns))[:400])
    return rows


def pack(file: str, data: Any) -> None:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (FOLDER / file).write_bytes(gzip.compress(text.encode(), mtime=0))


async def crowd(services: Services, engine: LocalEngine) -> None:
    out = []
    people: list[dict[str, Any]] = [
        {"name": "Arjun", "person": VOICE, "voice": CALM, "rows": sample()[0]["answers"][:2]},
        *CROWD,
    ]
    for k, one in enumerate(people):
        rows: list[dict[str, Any]] = one.get("rows") or await rows_of(services, engine, one, f"crowd{k}")
        sound, words = await said(engine, SORRY, one["voice"], one["person"])
        (FOLDER / "audio" / f"crowd{k}-sorry.mp3").write_bytes(to_mp3(sound))
        typed = measure(sound, words)[1]
        print("     ", " ".join(w["t"] for w in typed))
        out.append({
            "name": one["name"], "sorry": {"words": typed, "audio": f"crowd{k}-sorry.mp3"},
            "answers": [{key: r[key] for key in ("question", "turns", "points")} for r in rows],
        })  # fmt: skip
    pack("crowd.json.gz", out)


async def main(only: set[str]) -> None:
    engine = LocalEngine(ROOT / ".cache" / "models")
    await engine.prepare()
    settings = Settings(ai="off")
    services = Services(settings, None, engine, Claude(settings), RateLimiter())  # type: ignore[arg-type]
    folder: Path = FOLDER / "audio"
    folder.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240
    out: list[dict[str, Any]] = []
    for i, interview in enumerate(INTERVIEWS):
        if only and str(i) not in only:
            out.append(sample()[i])
            continue
        rows = await rows_of(services, engine, interview, str(i))
        summary = report.summary(rows)
        print(summary)
        made = {
            **{k: interview[k] for k in ("days_ago", "track", "title", "interviewer")},
            "summary": summary, "plan": [r["question"] for r in rows], "answers": rows, "spots": [],
        }  # fmt: skip
        if "again" in interview:
            # A retake belongs to a weak spot of an earlier interview: which one, and did it go well?
            first = out[interview["again"]]
            spot = next(
                n for n, s in enumerate(first["spots"]) if first["plan"][s["answer"]]["id"] == rows[0]["question"]["id"]
            )
            made["again"] = [interview["again"], spot]
            made["passed"] = answers.passed(first["spots"][spot], rows[0])
        else:
            made["spots"] = [asdict(s) for s in report.spots(rows)][:3]
        out.append(made)
    pack("sample.json.gz", out)
    if not only or "crowd" in only:
        sample.cache_clear()
        await crowd(services, engine)
    engine.close()


if __name__ == "__main__":
    asyncio.run(main(set(sys.argv[1:])))
