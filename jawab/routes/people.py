"""Guests, accounts, and taking your data with you."""

import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, EmailStr, StringConstraints

from jawab.core.errors import AppError, Invalid
from jawab.core.ratelimit import client_ip
from jawab.core.security import hash_password, new_token, token_hash, verify_password
from jawab.demo import clone
from jawab.routes.deps import COOKIE, Person, ServicesDep
from jawab.services import Services

router = APIRouter(tags=["people"])

Name = Annotated[str, StringConstraints(strip_whitespace=True, max_length=80)]
Password = Annotated[str, StringConstraints(min_length=10, max_length=200)]


class Account(BaseModel):
    name: Name = ""
    email: EmailStr
    password: Password


class SignIn(BaseModel):
    email: EmailStr
    password: str


class Change(BaseModel):
    name: Name | None = None
    settings: dict[str, bool | int | str] | None = None


class Delete(BaseModel):
    password: str = ""


def shown(person: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(person["id"]), "name": person["name"], "email": person["email"], "guest": person["password_hash"] is None,
        "settings": person["settings"], "expiresAt": person["expires_at"],
    }  # fmt: skip


async def open_session(services: Services, response: Response, person: UUID) -> None:
    token = new_token()
    days = services.settings.session_days
    await services.db.execute(
        "INSERT INTO session (token_hash, person_id, expires_at) VALUES ($1, $2, $3)",
        token_hash(token), person, datetime.now(UTC) + timedelta(days=days),
    )  # fmt: skip
    response.set_cookie(
        COOKIE,
        token,
        max_age=days * 86_400,
        httponly=True,
        samesite="lax",
        secure=services.settings.cookie_secure,
        path="/",
    )


@router.post("/guest")
async def guest(request: Request, response: Response, services: ServicesDep) -> dict[str, Any]:
    """A place to practise without an account, with one finished interview to look at."""
    services.limiter.hit(
        f"guest:{client_ip(request)}", capacity=80, per_seconds=3600
    )  # a class sits behind one address
    until = datetime.now(UTC) + timedelta(days=services.settings.guest_days)
    row = await services.db.fetchrow("INSERT INTO person (expires_at) VALUES ($1) RETURNING *", until)
    assert row is not None
    await clone.give(services.db, row["id"])
    await open_session(services, response, row["id"])
    return shown(dict(row))


@router.post("/account")
async def account(body: Account, request: Request, response: Response, services: ServicesDep) -> dict[str, Any]:
    """Make an account. A guest who is signed in keeps everything they have done."""
    services.limiter.hit(f"account:{client_ip(request)}", capacity=10, per_seconds=3600)
    db, hashed = services.db, hash_password(body.password, services.settings)
    if await db.fetchval("SELECT 1 FROM person WHERE lower(email) = lower($1)", body.email):
        raise AppError("EMAIL_TAKEN", "There is already an account with this address. Sign in instead.", 409)
    row = await db.fetchrow(
        """UPDATE person SET email = $2, password_hash = $3, name = $4, expires_at = NULL
           WHERE password_hash IS NULL AND id = (SELECT person_id FROM session WHERE token_hash = $1 AND expires_at > now())
           RETURNING *""",
        token_hash(request.cookies.get(COOKIE, "")), body.email, hashed, body.name,
    )  # fmt: skip
    if row is None:
        row = await db.fetchrow(
            "INSERT INTO person (email, password_hash, name) VALUES ($1, $2, $3) RETURNING *",
            body.email,
            hashed,
            body.name,
        )
    assert row is not None
    await open_session(services, response, row["id"])
    return shown(dict(row))


@router.post("/sign-in")
async def sign_in(body: SignIn, request: Request, response: Response, services: ServicesDep) -> dict[str, Any]:
    services.limiter.hit(f"sign-in:{client_ip(request)}", capacity=10, per_seconds=300)
    services.limiter.hit(f"sign-in:{body.email.lower()}", capacity=10, per_seconds=900)
    row = await services.db.fetchrow("SELECT * FROM person WHERE lower(email) = lower($1)", body.email)
    # Without an account the same work is done, so that the time does not say whether there is one.
    stored = (
        row["password_hash"] if row and row["password_hash"] else hash_password(secrets.token_hex(8), services.settings)
    )
    if not verify_password(stored, body.password, services.settings) or row is None:
        raise AppError("WRONG_LOGIN", "The address or the password is not right.", 401)
    await open_session(services, response, row["id"])
    return shown(dict(row))


@router.post("/sign-out", status_code=204)
async def sign_out(request: Request, response: Response, services: ServicesDep) -> None:
    if token := request.cookies.get(COOKIE):
        await services.db.execute("DELETE FROM session WHERE token_hash = $1", token_hash(token))
    response.delete_cookie(COOKIE, path="/")


@router.get("/me")
async def me(person: Person) -> dict[str, Any]:
    return shown(person)


@router.patch("/me")
async def change(body: Change, person: Person, services: ServicesDep) -> dict[str, Any]:
    if body.settings and len(str(body.settings)) > 2000:
        raise Invalid("These settings are too large.")
    row = await services.db.fetchrow(
        "UPDATE person SET name = coalesce($2, name), settings = settings || $3 WHERE id = $1 RETURNING *",
        person["id"], body.name, body.settings or {},
    )  # fmt: skip
    assert row is not None
    return shown(dict(row))


@router.delete("/me", status_code=204)
async def forget(body: Delete, person: Person, services: ServicesDep, response: Response) -> None:
    """Everything goes at once: interviews, recordings, stories, papers."""
    if person["password_hash"] and not verify_password(person["password_hash"], body.password, services.settings):
        raise AppError("WRONG_PASSWORD", "The password is not right.", 403)
    await services.db.execute("DELETE FROM person WHERE id = $1", person["id"])
    response.delete_cookie(COOKIE, path="/")


@router.get("/me/export")
async def export(person: Person, services: ServicesDep) -> JSONResponse:
    """Everything that is stored, except the recordings, which have addresses of their own."""
    out: dict[str, Any] = {"person": shown(person)}
    for table in ("interview", "paper", "own_question", "story", "spot"):
        out[table] = [
            dict(r) for r in await services.db.fetch(f"SELECT * FROM {table} WHERE person_id = $1", person["id"])
        ]
    out["answer"] = [
        dict(r)
        for r in await services.db.fetch(
            "SELECT a.* FROM answer a JOIN interview i ON i.id = a.interview_id WHERE i.person_id = $1", person["id"]
        )
    ]
    from fastapi.encoders import jsonable_encoder

    return JSONResponse(jsonable_encoder(out), headers={"Content-Disposition": 'attachment; filename="jawab.json"'})
