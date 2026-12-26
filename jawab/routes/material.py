"""What people bring along: stories, their CV, an advertisement, and questions of their own."""

import asyncio
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, File, Form, UploadFile
from pydantic import BaseModel, Field, StringConstraints

from jawab import papers
from jawab.bank import TRACKS, Point, Question, bank
from jawab.core.errors import Invalid, NotFound
from jawab.routes.deps import Person, ServicesDep

router = APIRouter(tags=["material"])

Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=3000)]
Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class Story(BaseModel):
    title: Line
    situation: Text = ""
    task: Text = ""
    action: Text = ""
    result: Text = ""
    skills: list[Line] = Field(default=[], max_length=8)


class OwnQuestion(BaseModel):
    ask: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=400)]
    points: list[Line] = Field(default=[], max_length=6)


# --- Stories ----------------------------------------------------------------------------------------


@router.get("/stories")
async def stories(person: Person, services: ServicesDep) -> dict[str, Any]:
    rows = await services.db.fetch("SELECT * FROM story WHERE person_id = $1 ORDER BY updated_at DESC", person["id"])
    skills = [
        {"skill": q.skill, "ask": q.ask, "id": q.id}
        for q in bank()["stories"]
        if q.id not in ("st-intro", "st-why-leave")
    ]
    return {"stories": [dict(r) for r in rows], "skills": skills}


@router.post("/stories", status_code=201)
async def add_story(body: Story, person: Person, services: ServicesDep) -> dict[str, Any]:
    if await services.db.fetchval("SELECT count(*) FROM story WHERE person_id = $1", person["id"]) >= 60:
        raise Invalid("Sixty stories are enough for every interview in the world.")
    row = await services.db.fetchrow(
        """INSERT INTO story (person_id, title, situation, task, action, result, skills)
           VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING *""",
        person["id"], body.title, body.situation, body.task, body.action, body.result, body.skills,
    )  # fmt: skip
    assert row is not None
    return dict(row)


@router.put("/stories/{story}")
async def change_story(story: UUID, body: Story, person: Person, services: ServicesDep) -> dict[str, Any]:
    row = await services.db.fetchrow(
        """UPDATE story SET title = $3, situation = $4, task = $5, action = $6, result = $7, skills = $8, updated_at = now()
           WHERE id = $1 AND person_id = $2 RETURNING *""",
        story, person["id"], body.title, body.situation, body.task, body.action, body.result, body.skills,
    )  # fmt: skip
    if row is None:
        raise NotFound("This story")
    return dict(row)


@router.delete("/stories/{story}", status_code=204)
async def remove_story(story: UUID, person: Person, services: ServicesDep) -> None:
    await services.db.execute("DELETE FROM story WHERE id = $1 AND person_id = $2", story, person["id"])


# --- Papers -----------------------------------------------------------------------------------------


@router.get("/papers")
async def all_papers(person: Person, services: ServicesDep) -> list[dict[str, Any]]:
    rows = await services.db.fetch(
        "SELECT id, kind, title, questions, created_at, length(body) AS size FROM paper WHERE person_id = $1 ORDER BY kind, created_at DESC",
        person["id"],
    )
    return [dict(r) for r in rows]


@router.post("/papers", status_code=201)
async def add_paper(
    person: Person, services: ServicesDep, kind: Annotated[Literal["cv", "job"], Form()],
    text: Annotated[str, Form(max_length=papers.MAX_CHARS)] = "", file: Annotated[UploadFile | None, File()] = None,
) -> list[dict[str, Any]]:  # fmt: skip
    """There is one CV and one advertisement at a time. New questions are made whenever one of them changes."""
    services.limiter.hit(f"paper:{person['id']}", capacity=15, per_seconds=3600)
    if file is not None and file.filename:
        limit = services.settings.max_upload_mb * 1_000_000
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise Invalid(f"The file is larger than {services.settings.max_upload_mb} MB.")
        title = file.filename[-120:]
        body = await asyncio.wait_for(asyncio.to_thread(papers.read, title, data), 20)
    else:
        body = papers.tidy(text)
        if len(body) < 80:
            raise Invalid("Please paste a little more, at least a few sentences.")
        title = "Your CV" if kind == "cv" else body.split("\n")[0][:80]
    async with services.db.transaction() as conn:
        await conn.execute("DELETE FROM paper WHERE person_id = $1 AND kind = $2", person["id"], kind)
        await conn.execute(
            "INSERT INTO paper (person_id, kind, title, body) VALUES ($1, $2, $3, $4)", person["id"], kind, title, body
        )
    await _ask_about(person["id"], services)
    return await all_papers(person, services)


@router.delete("/papers/{paper}")
async def remove_paper(paper: UUID, person: Person, services: ServicesDep) -> list[dict[str, Any]]:
    await services.db.execute("DELETE FROM paper WHERE id = $1 AND person_id = $2", paper, person["id"])
    await _ask_about(person["id"], services)
    return await all_papers(person, services)


async def _ask_about(person: UUID, services: ServicesDep) -> None:
    """The questions are kept with the CV, or with the advertisement when there is no CV."""
    rows = {
        r["kind"]: r for r in await services.db.fetch("SELECT id, kind, body FROM paper WHERE person_id = $1", person)
    }
    cv, job = (rows[k]["body"] if k in rows else "" for k in ("cv", "job"))
    found: list[Question] = []
    if cv and services.claude.on:
        found = await services.claude.plan(cv, job, 8)
    if not found:
        found = await asyncio.to_thread(papers.questions, cv, job, 8)
    home = rows.get("cv") or rows.get("job")
    if home is not None:
        await services.db.execute("UPDATE paper SET questions = '[]' WHERE person_id = $1", person)
        await services.db.execute(
            "UPDATE paper SET questions = $2 WHERE id = $1", home["id"], [q.dump() for q in found]
        )


# --- Questions --------------------------------------------------------------------------------------


@router.get("/questions")
async def questions(person: Person, services: ServicesDep) -> dict[str, Any]:
    done = {
        r["id"]: {"best": r["best"], "times": r["times"]}
        for r in await services.db.fetch(
            """SELECT a.question->>'id' AS id, max((a.score->>'total')::int) AS best, count(*) AS times
               FROM answer a JOIN interview i ON i.id = a.interview_id WHERE i.person_id = $1 AND NOT i.sample GROUP BY 1""",
            person["id"],
        )
    }
    own = await services.db.fetch(
        "SELECT id, question FROM own_question WHERE person_id = $1 ORDER BY created_at DESC", person["id"]
    )

    def shown(q: Question, name: str) -> dict[str, Any]:
        return {"id": name, "ask": q.ask, "topic": q.topic, "level": q.level, "points": [p.say for p in q.points],
                "done": done.get(q.id)}  # fmt: skip

    groups = [{"id": t.id, "name": t.name, "questions": [shown(q, q.id) for q in bank()[t.id]]} for t in TRACKS]
    groups.append(
        {"id": "stories", "name": "Stories, for every job", "questions": [shown(q, q.id) for q in bank()["stories"]]}
    )
    return {"groups": groups, "own": [shown(Question.load(r["question"]), str(r["id"])) for r in own]}


@router.post("/questions", status_code=201)
async def add_question(body: OwnQuestion, person: Person, services: ServicesDep) -> dict[str, Any]:
    if await services.db.fetchval("SELECT count(*) FROM own_question WHERE person_id = $1", person["id"]) >= 100:
        raise Invalid("You already have a hundred questions of your own.")
    points = [
        Point(p, f"The speaker mentions this: {p.rstrip('.')}.", [w for w in p.lower().split() if len(w) > 4], f"What about this: {p.rstrip('.?')}?")
        for p in body.points
    ] or [
        Point("Gives a concrete example", "The speaker gives a concrete example.", ["for example", "once", "when", "last"], "Can you give me an example?"),
        Point("Gives a reason", "The speaker explains the reason.", ["because", "reason", "so that", "that is why"], "Why is that?"),
        Point("Gives a result", "The speaker says what the result was.", ["result", "in the end", "now", "percent"], "And what came of it?"),
    ]  # fmt: skip
    question = Question("own", "Your question", body.ask, points, kind="topic")
    row = await services.db.fetchval(
        "INSERT INTO own_question (person_id, question) VALUES ($1, $2) RETURNING id", person["id"], question.dump()
    )
    question.id = f"own-{row}"
    await services.db.execute("UPDATE own_question SET question = $2 WHERE id = $1", row, question.dump())
    return {"id": str(row)}


@router.delete("/questions/{question}", status_code=204)
async def remove_question(question: UUID, person: Person, services: ServicesDep) -> None:
    await services.db.execute("DELETE FROM own_question WHERE id = $1 AND person_id = $2", question, person["id"])
