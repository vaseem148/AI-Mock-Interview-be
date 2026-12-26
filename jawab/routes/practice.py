"""Interviews, reports, weak spots, and the recordings."""

import random
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field, StringConstraints

from jawab import answers
from jawab.bank import INTERVIEWERS, TRACKS, Question, bank, find
from jawab.core.errors import Invalid, NotFound
from jawab.core.security import new_token, token_hash
from jawab.review import report
from jawab.review.habits import FAST, SLOW
from jawab.routes.deps import Person, ServicesDep, own_interview
from jawab.services import Services

router = APIRouter(tags=["practice"])

MINUTES = {5: 2, 10: 4, 20: 7, 30: 10}  # how many questions fit
KEEP = 60  # interviews of one person


class Wish(BaseModel):
    kind: Literal["interview", "taster", "single"] = "interview"
    track: str = "backend"
    level: int = Field(default=2, ge=1, le=3)
    minutes: Literal[5, 10, 20, 30] = 10
    interviewer: str = "meera"
    coach: bool = False
    question: str | None = None  # for a single one
    papers: bool = True  # ask about the CV when there is one


class Overrule(BaseModel):
    covered: bool


class Remark(BaseModel):
    answer: UUID
    turn: int = Field(ge=0, le=5)
    at: float = Field(ge=0, le=600)
    author: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
    body: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


@router.get("/start")
async def start(services: ServicesDep) -> dict[str, Any]:
    """What the start page needs to know."""
    questions = bank()
    return {
        "ready": services.engine.ready,
        "claude": services.claude.on,
        "tracks": [{"id": t.id, "name": t.name, "line": t.line, "questions": len(questions[t.id])} for t in TRACKS],
        "interviewers": [{"id": i.id, "name": i.name, "role": i.role, "line": i.line} for i in INTERVIEWERS],
        "stories": len(questions["stories"]),
    }


async def compose(services: Services, person: UUID, wish: Wish) -> list[Question]:
    """The questions of an interview: hello, the subject, stories, and the own CV in between.

    What was asked in the last interviews comes later, and the difficulty rises towards the end.
    """
    seen = {
        r["id"]: r["n"]
        for r in await services.db.fetch(
            """SELECT a.question->>'id' AS id, count(*) AS n FROM answer a JOIN interview i ON i.id = a.interview_id
               WHERE i.person_id = $1 AND NOT i.sample GROUP BY 1""",
            person,
        )
    }

    def pick(group: list[Question], count: int) -> list[Question]:
        fresh = sorted(group, key=lambda q: (seen.get(q.id, 0), abs(q.level - wish.level), random.random()))  # noqa: S311
        return sorted(fresh[:count], key=lambda q: q.level)

    count = MINUTES[wish.minutes]
    subject, stories = bank()[wish.track], bank()["stories"]
    opening = [q for q in stories if q.id == "st-intro"] if count >= 4 else []
    rest = count - len(opening)
    own: list[Question] = []
    if wish.papers and rest >= 3:
        rows = await services.db.fetch(
            "SELECT questions FROM paper WHERE person_id = $1 ORDER BY created_at DESC LIMIT 1", person
        )
        pool = [Question.load(q) for r in rows for q in r["questions"]]
        own = pool[: max(1, rest // 3)]
        rest -= len(own)
    told = pick([q for q in stories if q.id != "st-intro"], max(1, round(rest * 0.35)))
    topics = pick(subject, rest - len(told))
    middle = own + told
    out: list[Question] = list(opening)
    while topics or middle:  # one after the other, so that no block gets boring
        if topics:
            out.append(topics.pop(0))
        if middle:
            out.append(middle.pop(0))
    return out


@router.post("/interviews", status_code=201)
async def begin(wish: Wish, person: Person, services: ServicesDep) -> dict[str, Any]:
    services.limiter.hit(f"begin:{person['id']}", capacity=20, per_seconds=3600)
    if wish.track not in {t.id for t in TRACKS}:
        raise Invalid("This track does not exist.")
    if await services.db.fetchval("SELECT count(*) FROM interview WHERE person_id = $1", person["id"]) >= KEEP * 4:
        raise Invalid("That is a lot of interviews. Please delete some old ones first.")
    name = next(t.name for t in TRACKS if t.id == wish.track)
    if wish.kind == "interview":
        plan = await compose(services, person["id"], wish)
        title = name
    else:
        question = await a_question(services, person["id"], wish.question or "st-proud")
        plan, title = [question], question.topic
    row = await services.db.fetchval(
        """INSERT INTO interview (person_id, kind, track, title, interviewer, coach, plan)
           VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id""",
        person["id"], wish.kind, wish.track, title, wish.interviewer, wish.coach, [q.dump() for q in plan],
    )  # fmt: skip
    return {"id": str(row)}


async def a_question(services: Services, person: UUID, name: str) -> Question:
    if found := find(name):
        return found
    try:
        row = await services.db.fetchval(
            "SELECT question FROM own_question WHERE id = $1 AND person_id = $2", UUID(name), person
        )
    except ValueError:
        row = None
    if row is None:
        raise NotFound("This question")
    return Question.load(row)


@router.post("/interviews/{interview}/ticket")
async def ticket(interview: UUID, person: Person, services: ServicesDep) -> dict[str, Any]:
    """The voice goes straight to this server and not through the web app, so it needs a key of its own."""
    row = await own_interview(services, person, interview)
    if row["status"] == "done":
        raise Invalid("This interview is over.", "OVER")
    token = new_token()
    await services.db.execute("DELETE FROM ticket WHERE expires_at < now()")
    await services.db.execute(
        "INSERT INTO ticket (token_hash, interview_id, expires_at) VALUES ($1, $2, $3)",
        token_hash(token), interview, datetime.now(UTC) + timedelta(seconds=60),
    )  # fmt: skip
    return {"ticket": token, "kind": row["kind"], "interviewer": row["interviewer"], "coach": row["coach"],
            "title": row["title"], "questions": len(row["plan"])}  # fmt: skip


@router.get("/interviews")
async def interviews(person: Person, services: ServicesDep) -> list[dict[str, Any]]:
    rows = await services.db.fetch(
        """SELECT i.id, i.kind, i.track, i.title, i.interviewer, i.status, i.summary, i.sample, i.created_at,
                  jsonb_array_length(i.plan) AS questions, (SELECT count(*) FROM answer a WHERE a.interview_id = i.id) AS answered,
                  (SELECT jsonb_build_object('pace', round(avg(nullif((a.measures->>'pace')::numeric, 0))),
                          'fillers', sum((a.measures->>'fillers')::numeric), 'seconds', sum((a.measures->>'seconds')::numeric))
                   FROM answer a WHERE a.interview_id = i.id) AS voice
           FROM interview i WHERE i.person_id = $1 AND i.kind <> 'retake' ORDER BY i.created_at DESC LIMIT 100""",
        person["id"],
    )
    return [dict(r) for r in rows]


def answer_shown(a: dict[str, Any]) -> dict[str, Any]:
    question = dict(a["question"])
    return {
        "id": str(a["id"]), "no": a["no"], "ask": question["ask"], "topic": question["topic"], "kind": question["kind"],
        "strong": question["strong"], "source": question["source"], "skill": question["skill"], "turns": a["turns"],
        "points": a["points"], "findings": a["findings"], "measures": a["measures"], "score": a["score"], "note": a["note"],
    }  # fmt: skip


async def report_of(services: Services, row: dict[str, Any]) -> dict[str, Any]:
    found = await answers.load(services, row["id"])
    remarks = await services.db.fetch(
        """SELECT c.id, c.answer_id, c.turn, c.at, c.author, c.body, c.created_at FROM comment c
           JOIN answer a ON a.id = c.answer_id WHERE a.interview_id = $1 ORDER BY c.at""",
        row["id"],
    )
    return {
        "id": str(row["id"]), "kind": row["kind"], "track": row["track"], "title": row["title"], "status": row["status"],
        "interviewer": row["interviewer"], "summary": row["summary"], "sample": row["sample"], "createdAt": row["created_at"],
        "questions": len(row["plan"]), "answers": [answer_shown(a) for a in found], "comments": [dict(r) for r in remarks],
        "limits": {"fast": FAST, "slow": SLOW, "content": report.CONTENT, "delivery": report.DELIVERY},
    }  # fmt: skip


@router.get("/interviews/{interview}")
async def one(interview: UUID, person: Person, services: ServicesDep) -> dict[str, Any]:
    row = await own_interview(services, person, interview)
    out = await report_of(services, row)
    out["spots"] = [
        dict(r)
        for r in await services.db.fetch(
            """SELECT s.id, s.answer_id, s.kind, s.title, s.detail, s.points, s.step, s.due_at, s.closed_at
               FROM spot s JOIN answer a ON a.id = s.answer_id WHERE a.interview_id = $1 ORDER BY s.created_at, s.id""",
            interview,
        )
    ]
    if row["kind"] == "retake" and row["spot_id"]:
        spot = await services.db.fetchrow("SELECT * FROM spot WHERE id = $1", row["spot_id"])
        if spot:
            before = await services.db.fetchrow("SELECT * FROM answer WHERE id = $1", spot["answer_id"])
            assert before is not None
            out["spot"] = dict(spot)
            out["before"] = answer_shown(dict(before))
            out["passed"] = bool(out["answers"]) and answers.passed(dict(spot), dict(out["answers"][0]))
            out["tries"] = await services.db.fetchval(
                "SELECT count(*) FROM interview WHERE spot_id = $1 AND status = 'done'", row["spot_id"]
            )
    share = await services.db.fetchrow(
        "SELECT expires_at FROM share WHERE interview_id = $1 AND expires_at > now()", interview
    )
    out["sharedUntil"] = share["expires_at"] if share else None
    if row["circle_id"]:
        out["host"] = await services.db.fetchval("SELECT host FROM circle WHERE id = $1", row["circle_id"])
    return out


@router.post("/interviews/{interview}/finish")
async def finish(interview: UUID, person: Person, services: ServicesDep) -> dict[str, Any]:
    """Stop early. The report is written about the answers that are there."""
    await own_interview(services, person, interview)
    if not await services.db.fetchval("SELECT 1 FROM answer WHERE interview_id = $1 LIMIT 1", interview):
        await services.db.execute("DELETE FROM interview WHERE id = $1", interview)
        return {"id": None}
    await answers.finish(services, interview)
    return {"id": str(interview)}


@router.delete("/interviews/{interview}", status_code=204)
async def remove(interview: UUID, person: Person, services: ServicesDep) -> None:
    await own_interview(services, person, interview)
    async with services.db.transaction() as conn:
        await conn.execute(
            """DELETE FROM audio WHERE person_id = $2 AND id IN (
                 SELECT (t->>'audio')::uuid FROM answer a JOIN interview i ON i.id = a.interview_id, jsonb_array_elements(a.turns) t
                 WHERE (i.id = $1 OR i.spot_id IN (SELECT s.id FROM spot s JOIN answer b ON b.id = s.answer_id WHERE b.interview_id = $1))
                   AND t->>'audio' IS NOT NULL)""",
            interview, person["id"],
        )  # fmt: skip
        await conn.execute("DELETE FROM interview WHERE id = $1", interview)


@router.put("/answers/{answer}/points/{n}")
async def overrule(answer: UUID, n: int, body: Overrule, person: Person, services: ServicesDep) -> dict[str, Any]:
    """The judge is a small model and is wrong about one time in six. The person has the last word."""
    async with services.db.transaction() as conn:
        row = await conn.fetchrow(
            """SELECT a.* FROM answer a JOIN interview i ON i.id = a.interview_id
               WHERE a.id = $1 AND i.person_id = $2 FOR UPDATE OF a""",
            answer, person["id"],
        )  # fmt: skip
        if row is None or not 0 <= n < len(row["points"]):
            raise NotFound("This point")
        points = row["points"]
        points[n] |= {"covered": body.covered, "helped": False, "overruled": True}
        score = report.score(points, row["findings"], row["measures"]["words"])
        await conn.execute("UPDATE answer SET points = $2, score = $3 WHERE id = $1", answer, points, score)
        rows = await conn.fetch("SELECT * FROM answer WHERE interview_id = $1 ORDER BY no", row["interview_id"])
        summary = report.summary([dict(r) for r in rows])
        await conn.execute("UPDATE interview SET summary = $2 WHERE id = $1", row["interview_id"], summary)
    return {"points": points, "score": score, "summary": summary}


# --- Weak spots -------------------------------------------------------------------------------------


@router.get("/spots")
async def spots(person: Person, services: ServicesDep) -> list[dict[str, Any]]:
    rows = await services.db.fetch(
        """SELECT s.id, s.kind, s.title, s.detail, s.points, s.step, s.due_at, s.closed_at, s.created_at, a.question->>'ask' AS ask,
                  a.question->>'topic' AS topic, a.interview_id, i.interviewer,
                  (SELECT jsonb_agg(jsonb_build_object('id', r.id, 'score', r.summary->'score', 'at', r.ended_at) ORDER BY r.ended_at)
                   FROM interview r WHERE r.spot_id = s.id AND r.status = 'done') AS tries, a.score->'total' AS score,
                  (SELECT jsonb_agg(p->>'say') FROM jsonb_array_elements(a.points) WITH ORDINALITY x(p, k)
                   WHERE s.points @> to_jsonb((k - 1)::int)) AS missing
           FROM spot s JOIN answer a ON a.id = s.answer_id JOIN interview i ON i.id = a.interview_id
           WHERE s.person_id = $1 ORDER BY s.closed_at IS NOT NULL, s.due_at, s.created_at""",
        person["id"],
    )
    return [dict(r) for r in rows]


@router.post("/spots/{spot}/retake", status_code=201)
async def retake(spot: UUID, person: Person, services: ServicesDep) -> dict[str, Any]:
    row = await services.db.fetchrow(
        """SELECT s.*, a.question, i.track, i.interviewer FROM spot s JOIN answer a ON a.id = s.answer_id
           JOIN interview i ON i.id = a.interview_id WHERE s.id = $1 AND s.person_id = $2""",
        spot, person["id"],
    )  # fmt: skip
    if row is None:
        raise NotFound("This weak spot")
    made = await services.db.fetchval(
        """INSERT INTO interview (person_id, kind, track, title, interviewer, coach, plan, spot_id)
           VALUES ($1, 'retake', $2, $3, $4, true, $5, $6) RETURNING id""",
        person["id"], row["track"], row["title"], row["interviewer"], [row["question"]], spot,
    )  # fmt: skip
    return {"id": str(made)}


@router.delete("/spots/{spot}", status_code=204)
async def close_spot(spot: UUID, person: Person, services: ServicesDep) -> None:
    done = await services.db.fetchval(
        "UPDATE spot SET closed_at = now() WHERE id = $1 AND person_id = $2 RETURNING id", spot, person["id"]
    )
    if done is None:
        raise NotFound("This weak spot")


# --- Recordings -------------------------------------------------------------------------------------


async def recording(services: Services, request: Request, audio: UUID, person: UUID) -> Response:
    """Players jump to a second by asking for a range of bytes."""
    size = await services.db.fetchval(
        "SELECT octet_length(data) FROM audio WHERE id = $1 AND person_id = $2", audio, person
    )
    if size is None:
        raise NotFound("This recording")
    first, last, status = 0, size - 1, 200
    wanted = request.headers.get("range", "")
    if wanted.startswith("bytes=") and "," not in wanted:
        a, _, b = wanted[6:].partition("-")
        try:
            first, last = (int(a), min(int(b), size - 1) if b else size - 1) if a else (max(0, size - int(b)), size - 1)
        except ValueError:
            first, last = 0, size - 1
        if first > last or first >= size:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        status = 206
    data = await services.db.fetchval(
        "SELECT substring(data FROM $2 FOR $3) FROM audio WHERE id = $1", audio, first + 1, last - first + 1
    )
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, max-age=86400"}
    if status == 206:
        headers["Content-Range"] = f"bytes {first}-{last}/{size}"
    return Response(data, status, headers, "audio/mpeg")


@router.get("/audio/{audio}")
async def own_recording(audio: UUID, request: Request, person: Person, services: ServicesDep) -> Response:
    return await recording(services, request, audio, person["id"])


# --- Showing a report to somebody else --------------------------------------------------------------


@router.put("/interviews/{interview}/share")
async def share(interview: UUID, person: Person, services: ServicesDep) -> dict[str, Any]:
    """A new link each time; the old one stops working."""
    row = await own_interview(services, person, interview)
    if row["status"] != "done":
        raise Invalid("There is no report yet.")
    token, until = new_token(), datetime.now(UTC) + timedelta(days=14)
    await services.db.execute(
        """INSERT INTO share (token_hash, interview_id, expires_at) VALUES ($1, $2, $3)
           ON CONFLICT (interview_id) DO UPDATE SET token_hash = excluded.token_hash, expires_at = excluded.expires_at""",
        token_hash(token), interview, until,
    )  # fmt: skip
    return {"url": f"{services.settings.web_url}/shared/{token}", "until": until}


@router.delete("/interviews/{interview}/share", status_code=204)
async def unshare(interview: UUID, person: Person, services: ServicesDep) -> None:
    await own_interview(services, person, interview)
    await services.db.execute("DELETE FROM share WHERE interview_id = $1", interview)


async def shared_row(services: Services, token: str) -> dict[str, Any]:
    row = await services.db.fetchrow(
        """SELECT i.*, p.name AS person_name FROM share s JOIN interview i ON i.id = s.interview_id JOIN person p ON p.id = i.person_id
           WHERE s.token_hash = $1 AND s.expires_at > now()""",
        token_hash(token),
    )
    if row is None:
        raise NotFound("This link")
    return dict(row)


@router.get("/shared/{token}")
async def shared(token: str, services: ServicesDep) -> dict[str, Any]:
    row = await shared_row(services, token)
    return await report_of(services, row) | {"name": row["person_name"]}


@router.get("/shared/{token}/audio/{audio}")
async def shared_recording(token: str, audio: UUID, request: Request, services: ServicesDep) -> Response:
    row = await shared_row(services, token)
    part = await services.db.fetchval(
        "SELECT 1 FROM answer a, jsonb_array_elements(a.turns) t WHERE a.interview_id = $1 AND t->>'audio' = $2",
        row["id"],
        str(audio),
    )
    if part is None:
        raise NotFound("This recording")
    return await recording(services, request, audio, row["person_id"])


@router.post("/shared/{token}/comments", status_code=201)
async def comment(token: str, body: Remark, services: ServicesDep) -> dict[str, Any]:
    row = await shared_row(services, token)
    services.limiter.hit(f"comment:{row['id']}", capacity=30, per_seconds=3600)
    if not await services.db.fetchval(
        "SELECT 1 FROM answer WHERE id = $1 AND interview_id = $2", body.answer, row["id"]
    ):
        raise NotFound("This answer")
    if await services.db.fetchval(
        "SELECT count(*) FROM comment c JOIN answer a ON a.id = c.answer_id WHERE a.interview_id = $1", row["id"]
    ) >= 200:  # fmt: skip
        raise Invalid("There are already very many comments here.")
    made = await services.db.fetchrow(
        "INSERT INTO comment (answer_id, turn, at, author, body) VALUES ($1, $2, $3, $4, $5) RETURNING *",
        body.answer, body.turn, body.at, body.author, body.body,
    )  # fmt: skip
    assert made is not None
    return dict(made)
