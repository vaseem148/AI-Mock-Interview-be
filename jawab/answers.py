"""An answer: judging it, storing it, and what follows from it for the report and for practice."""

import asyncio
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from jawab.bank import Question
from jawab.review import coverage, habits, report
from jawab.room.ear import Turn
from jawab.services import Services
from jawab.speech.measures import Measures, measure
from jawab.speech.sound import to_mp3


def together(turns: Sequence[dict[str, Any]]) -> list[str]:
    return [w["t"] for t in turns for w in t["words"]]


async def write_down(ask: str, turn: Turn) -> dict[str, Any]:
    """The words of one turn, each with its loudness and length, what can be measured, and the recording."""
    if turn.typed or not turn.words:
        words = [{"t": w.text, "s": 0, "e": 0, "v": 0, "w": 1} for w in turn.words]
        return {
            "ask": ask,
            "words": words,
            "measures": asdict(Measures(words=len(words))),
            "audio": None,
            "typed": turn.typed,
        }
    (m, words), data = await asyncio.gather(
        asyncio.to_thread(measure, turn.sound, turn.words), asyncio.to_thread(to_mp3, turn.sound)
    )
    sound = (len(turn.sound) / 16_000, data)
    return {"ask": ask, "words": words, "measures": asdict(m), "audio": sound, "typed": False}


async def judge(services: Services, question: Question, turns: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The points: made in the first answer, only after a second question, or not at all.

    `from` and `to` count through the words of all turns, one after the other.
    """
    if not turns or not question.points:
        return []
    first = [w["t"] for w in turns[0]["words"]]
    whole = together(turns)
    before = await coverage.cover(services.engine, first, question.points)
    after = before if len(turns) == 1 else await coverage.cover(services.engine, whole, question.points)
    out = []
    for point, a, b in zip(question.points, before, after, strict=True):
        best = a if a.covered else b
        out.append({"say": point.say, **best.dump(), "helped": best.covered and not a.covered})
    return out


def total(turns: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The measures of all turns of an answer in one."""
    ms = [t["measures"] for t in turns if t["measures"]["words"]]
    words = sum(m["words"] for m in ms)
    if not ms:
        return {"words": 0, "seconds": 0, "pace": 0, "fillers": 0, "delay": 0, "lively": 0, "pause": 0}
    return {
        "words": words,
        "seconds": round(sum(m["seconds"] for m in ms), 1),
        "pace": round(sum(m["pace"] * m["words"] for m in ms) / max(1, sum(m["words"] for m in ms if m["pace"]))),
        "fillers": sum(m["fillers"] for m in ms),
        "delay": ms[0]["delay"],
        "lively": ms[0]["lively"],
        "pause": max((p[1] for m in ms for p in m["pauses"]), default=0),
    }


def findings(question: Question, turns: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Habits are looked for in the first answer. What comes after a second question is short anyway."""
    if not turns or not turns[0]["words"]:
        return []
    first = turns[0]
    m = Measures(**first["measures"])
    found = habits.look(first["words"], m, story=question.kind != "topic")
    if first["typed"]:
        found = [f for f in found if f.kind in ("short", "we", "number", "hedge")]
    return [f.dump() for f in found]


async def save(services: Services, person: UUID, interview: UUID, no: int, question: Question,
               turns: Sequence[dict[str, Any]], points: list[dict[str, Any]]) -> UUID:  # fmt: skip
    """Store an answer together with its recordings, so that none is left over when somebody leaves in between."""
    found = findings(question, turns)
    measures = total(turns)
    marks = report.score(points, found, measures["words"])
    async with services.db.transaction() as conn:
        stored = []
        for turn in turns:
            if turn["audio"]:
                audio = await conn.fetchval(
                    "INSERT INTO audio (person_id, seconds, data) VALUES ($1, $2, $3) RETURNING id",
                    person,
                    *turn["audio"],
                )
                turn = turn | {"audio": str(audio)}
            stored.append(turn)
        row: UUID = await conn.fetchval(
            """INSERT INTO answer (interview_id, no, question, turns, points, findings, measures, score)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
               ON CONFLICT (interview_id, no) DO UPDATE SET turns = excluded.turns, points = excluded.points,
                   findings = excluded.findings, measures = excluded.measures, score = excluded.score, note = NULL
               RETURNING id""",
            interview, no, question.dump(), stored, points, found, measures, marks,
        )  # fmt: skip
    return row


async def load(services: Services, interview: UUID) -> list[dict[str, Any]]:
    rows = await services.db.fetch("SELECT * FROM answer WHERE interview_id = $1 ORDER BY no", interview)
    return [dict(r) for r in rows]


async def review(services: Services, answer: dict[str, Any]) -> None:
    """Ask Claude for a second look, when there is one. Its verdict counts more than that of the small judge."""
    question = Question.load(answer["question"])
    words = together(answer["turns"])
    if len(words) < 8 or not question.points:
        return
    found = await services.claude.review(question, words)
    if found is None:
        return
    first = len(answer["turns"][0]["words"])
    for n, point in enumerate(answer["points"]):
        if n not in found["points"]:
            continue
        place = found["points"][n]
        if place:
            point.update({"covered": True, "from": place[0], "to": place[1], "helped": place[0] >= first})
        else:
            point.update({"covered": False, "helped": False})
    answer["note"] = {"note": found["note"], "better": found["better"]}
    answer["score"] = report.score(answer["points"], answer["findings"], answer["measures"]["words"])
    await services.db.execute(
        "UPDATE answer SET points = $2, note = $3, score = $4 WHERE id = $1",
        answer["id"], answer["points"], answer["note"], answer["score"],
    )  # fmt: skip


async def finish(services: Services, interview: UUID) -> None:
    """Write the report. Running it again changes nothing."""
    row = await services.db.fetchrow("SELECT * FROM interview WHERE id = $1", interview)
    if row is None or row["status"] == "done":
        return
    answers = await load(services, interview)
    if services.claude.on and not row["sample"]:
        await asyncio.gather(*(review(services, a) for a in answers))
    async with services.db.transaction() as conn:
        done = await conn.fetchval(
            "UPDATE interview SET status = 'done', summary = $2, ended_at = now() WHERE id = $1 AND status <> 'done' RETURNING id",
            interview, report.summary(answers),
        )  # fmt: skip
        if done is None:
            return
        if row["kind"] == "retake":
            await _grade(conn, row, answers)
        elif row["kind"] != "taster":
            for s in report.spots(answers):
                await conn.execute(
                    "INSERT INTO spot (person_id, answer_id, kind, title, detail, points) VALUES ($1, $2, $3, $4, $5, $6)",
                    row["person_id"], answers[s.answer]["id"], s.kind, s.title, s.detail, s.points,
                )  # fmt: skip


def passed(spot: dict[str, Any], answer: dict[str, Any]) -> bool:
    if not answer["measures"]["words"]:
        return False
    if spot["kind"] == "points":
        return all(answer["points"][n]["covered"] and not answer["points"][n].get("helped") for n in spot["points"])
    return answer["measures"]["words"] >= habits.TOO_SHORT and all(
        f["kind"] != spot["kind"] for f in answer["findings"]
    )


async def _grade(conn: Any, interview: Any, answers: list[dict[str, Any]]) -> None:
    """A good retake comes back later each time, a bad one tomorrow."""
    spot = await conn.fetchrow("SELECT * FROM spot WHERE id = $1 FOR UPDATE", interview["spot_id"])
    if spot is None or not answers or spot["closed_at"] is not None:
        return
    good = passed(dict(spot), answers[0])
    now = datetime.now(UTC)
    if good and spot["step"] >= len(report.STEPS):
        await conn.execute("UPDATE spot SET step = step + 1, closed_at = $2 WHERE id = $1", spot["id"], now)
    elif good:
        due = now + timedelta(days=report.STEPS[spot["step"]])
        await conn.execute("UPDATE spot SET step = step + 1, due_at = $2 WHERE id = $1", spot["id"], due)
    else:
        await conn.execute("UPDATE spot SET step = 0, due_at = $2 WHERE id = $1", spot["id"], now + timedelta(days=1))
