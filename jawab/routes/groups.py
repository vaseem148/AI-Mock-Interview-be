"""Groups: one link for many candidates, the same questions for all of them, and one person who may watch."""

import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field, StringConstraints

from jawab.bank import TRACKS, interviewer
from jawab.core.errors import Invalid, NotFound
from jawab.core.security import new_token, token_hash
from jawab.demo import crowd
from jawab.routes.deps import Person, ServicesDep
from jawab.routes.practice import Wish, compose, recording, report_of
from jawab.services import Services

router = APIRouter(tags=["groups"])

LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"  # without those that look alike
MOST = 60  # candidates in a group
KEPT_DAYS = 30  # how long the interview of a guest stays, so that there is time to read it

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]


class NewGroup(BaseModel):
    title: Name
    host: Name
    track: str = "backend"
    level: int = Field(default=2, ge=1, le=3)
    minutes: Literal[5, 10, 20] = 5
    interviewer: str = "meera"


class Door(BaseModel):
    open: bool


class Hello(BaseModel):
    name: Name


async def own_group(services: Services, person: dict[str, Any], group: UUID) -> dict[str, Any]:
    row = await services.db.fetchrow("SELECT * FROM circle WHERE id = $1 AND owner_id = $2", group, person["id"])
    if row is None:
        raise NotFound("This group")
    return dict(row)


def shown(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]), "title": row["title"], "host": row["host"], "track": row["track"], "interviewer": row["interviewer"],
        "code": row["code"], "open": row["open"], "sample": row["sample"], "createdAt": row["created_at"],
        "questions": [{"id": q["id"], "ask": q["ask"], "topic": q["topic"], "points": len(q["points"])} for q in row["plan"]],
    }  # fmt: skip


@router.get("/groups")
async def groups(person: Person, services: ServicesDep) -> list[dict[str, Any]]:
    rows = await services.db.fetch(
        """SELECT c.*, count(i.id) AS candidates, count(i.id) FILTER (WHERE i.status = 'done') AS done
           FROM circle c LEFT JOIN interview i ON i.circle_id = c.id WHERE c.owner_id = $1 GROUP BY c.id ORDER BY c.created_at DESC""",
        person["id"],
    )
    return [
        shown(dict(r)) | {"candidates": r["candidates"], "done": r["done"], "now": len(services.gallery.now(r["id"]))}
        for r in rows
    ]


@router.post("/groups", status_code=201)
async def make(body: NewGroup, person: Person, services: ServicesDep) -> dict[str, Any]:
    if body.track not in {t.id for t in TRACKS}:
        raise Invalid("This track does not exist.")
    if await services.db.fetchval("SELECT count(*) FROM circle WHERE owner_id = $1", person["id"]) >= 30:
        raise Invalid("Thirty groups are the limit. Delete one that you no longer need.")
    wish = Wish(track=body.track, level=body.level, minutes=body.minutes, papers=False)
    plan = [q.dump() for q in await compose(services, person["id"], wish)]
    made = await services.db.fetchval(
        """INSERT INTO circle (owner_id, title, host, track, interviewer, plan, code) VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id""",
        person["id"], body.title, body.host, body.track, interviewer(body.interviewer).id, plan, new_code(),
    )  # fmt: skip
    return {"id": str(made)}


@router.post("/groups/sample", status_code=201)
async def sample(person: Person, services: ServicesDep, request: Request) -> dict[str, Any]:
    """Four sample candidates come in and answer, so that somebody who is alone can see a full group."""
    services.limiter.hit(f"sample:{person['id']}", capacity=10, per_seconds=3600)
    for old in await services.db.fetch("SELECT id FROM circle WHERE owner_id = $1 AND sample", person["id"]):
        await clear(services, old["id"])
    return {"id": str(await crowd.come(services, request.app.state.voice_box, person, new_code()))}


def new_code() -> str:
    return "".join(secrets.choice(LETTERS) for _ in range(10))


@router.get("/groups/{group}")
async def one(group: UUID, person: Person, services: ServicesDep) -> dict[str, Any]:
    row = await own_group(services, person, group)
    now = services.gallery.now(group)
    candidates = [
        dict(r) | {"id": str(r["id"]), "now": now.get(str(r["id"]))}
        for r in await services.db.fetch(
            """SELECT i.id, i.candidate, i.status, i.summary, i.sample, i.created_at, i.ended_at,
                      (SELECT coalesce(jsonb_agg(jsonb_build_object('no', a.no, 'q', a.question->>'id', 'score', a.score->'total', 'pace', a.measures->'pace',
                              'fillers', a.measures->'fillers', 'seconds', a.measures->'seconds',
                              'made', (SELECT count(*) FROM jsonb_array_elements(a.points) p WHERE (p->>'covered')::bool),
                              'points', jsonb_array_length(a.points)) ORDER BY a.no), '[]')
                       FROM answer a WHERE a.interview_id = i.id) AS answers
               FROM interview i WHERE i.circle_id = $1 ORDER BY i.created_at""",
            group,
        )
    ]
    return shown(row) | {"link": f"{services.settings.web_url}/join/{row['code']}", "candidates": candidates}


@router.patch("/groups/{group}")
async def door(group: UUID, body: Door, person: Person, services: ServicesDep) -> dict[str, Any]:
    await own_group(services, person, group)
    await services.db.execute("UPDATE circle SET open = $2 WHERE id = $1", group, body.open)
    return {"open": body.open}


async def clear(services: Services, group: UUID) -> None:
    crowd.leave(services, group)
    async with services.db.transaction() as conn:
        await conn.execute(
            "DELETE FROM person p USING interview i WHERE i.person_id = p.id AND i.circle_id = $1 AND i.sample", group
        )
        await conn.execute("DELETE FROM circle WHERE id = $1", group)
    services.gallery.close(group)


@router.delete("/groups/{group}", status_code=204)
async def remove(group: UUID, person: Person, services: ServicesDep) -> None:
    """The interviews stay with the candidates. Only the view of them is gone."""
    await own_group(services, person, group)
    await clear(services, group)


@router.post("/groups/{group}/ticket")
async def ticket(group: UUID, person: Person, services: ServicesDep) -> dict[str, Any]:
    await own_group(services, person, group)
    token = new_token()
    await services.db.execute(
        "INSERT INTO ticket (token_hash, circle_id, expires_at) VALUES ($1, $2, $3)",
        token_hash(token), group, datetime.now(UTC) + timedelta(seconds=60),
    )  # fmt: skip
    return {"ticket": token}


# --- Reading and listening ----------------------------------------------------------------------------


@router.get("/groups/{group}/interviews/{interview}")
async def candidate(group: UUID, interview: UUID, person: Person, services: ServicesDep) -> dict[str, Any]:
    await own_group(services, person, group)
    row = await services.db.fetchrow("SELECT * FROM interview WHERE id = $1 AND circle_id = $2", interview, group)
    if row is None:
        raise NotFound("This interview")
    return await report_of(services, dict(row)) | {"name": row["candidate"]}


@router.get("/groups/{group}/audio/{audio}")
async def heard(group: UUID, audio: UUID, request: Request, person: Person, services: ServicesDep) -> Response:
    await own_group(services, person, group)
    owner = await services.db.fetchval(
        """SELECT i.person_id FROM interview i JOIN answer a ON a.interview_id = i.id, jsonb_array_elements(a.turns) t
           WHERE i.circle_id = $1 AND t->>'audio' = $2""",
        group, str(audio),
    )  # fmt: skip
    if owner is None:
        raise NotFound("This recording")
    return await recording(services, request, audio, owner)


# --- The candidate's side -----------------------------------------------------------------------------


@router.get("/join/{code}")
async def invitation(code: str, services: ServicesDep) -> dict[str, Any]:
    row = await services.db.fetchrow("SELECT * FROM circle WHERE code = $1", code)
    if row is None:
        raise NotFound("This invitation")
    who = interviewer(row["interviewer"])
    return {
        "title": row["title"], "host": row["host"], "open": row["open"], "questions": len(row["plan"]),
        "track": next(t.name for t in TRACKS if t.id == row["track"]),
        "interviewer": who.id, "role": who.role, "keptDays": KEPT_DAYS,
    }  # fmt: skip


@router.post("/join/{code}", status_code=201)
async def join(code: str, body: Hello, person: Person, services: ServicesDep) -> dict[str, Any]:
    """The interview belongs to the candidate. Coming back through the same link leads to the same interview."""
    services.limiter.hit(f"join:{person['id']}", capacity=20, per_seconds=3600)
    async with services.db.transaction() as conn:
        row = await conn.fetchrow("SELECT * FROM circle WHERE code = $1 FOR UPDATE", code)
        if row is None:
            raise NotFound("This invitation")
        known = await conn.fetchval(
            "SELECT id FROM interview WHERE circle_id = $1 AND person_id = $2", row["id"], person["id"]
        )
        if known is None:
            if not row["open"]:
                raise Invalid(f"{row['host']} has closed this group.", "CLOSED")
            if await conn.fetchval("SELECT count(*) FROM interview WHERE circle_id = $1", row["id"]) >= MOST:
                raise Invalid("This group is full.", "FULL")
            known = await conn.fetchval(
                """INSERT INTO interview (person_id, kind, track, title, interviewer, plan, circle_id, candidate)
                   VALUES ($1, 'interview', $2, $3, $4, $5, $6, $7) RETURNING id""",
                person["id"], row["track"], row["title"], row["interviewer"], row["plan"], row["id"], body.name,
            )  # fmt: skip
        await conn.execute(
            """UPDATE person SET name = CASE WHEN name = '' THEN $2 ELSE name END,
                      expires_at = greatest(expires_at, $3) WHERE id = $1""",
            person["id"], body.name, datetime.now(UTC) + timedelta(days=KEPT_DAYS),
        )  # fmt: skip
    services.gallery.changed(row["id"])
    return {"id": str(known)}
