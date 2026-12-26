"""Who is asking? The session cookie says so, and every query uses the answer."""

from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, Request

from jawab.core.config import Settings
from jawab.core.errors import AppError, Forbidden, Unauthorized
from jawab.core.security import token_hash
from jawab.services import Services

COOKIE = "jawab"


def services_of(request: Request) -> Services:
    found: Services = request.app.state.services
    return found


ServicesDep = Annotated[Services, Depends(services_of)]


async def person_of(request: Request, services: ServicesDep) -> dict[str, Any]:
    token = request.cookies.get(COOKIE)
    row = token and await services.db.fetchrow(
        """SELECT p.* FROM session s JOIN person p ON p.id = s.person_id
           WHERE s.token_hash = $1 AND s.expires_at > now() AND (p.expires_at IS NULL OR p.expires_at > now())""",
        token_hash(token),
    )
    if not row:
        raise Unauthorized
    return dict(row)


Person = Annotated[dict[str, Any], Depends(person_of)]


def check_origin(request: Request, settings: Settings) -> None:
    """A cookie is sent along with requests that other websites cause. Those are turned away here."""
    origin = request.headers.get("origin")
    if origin is not None and origin.rstrip("/") not in settings.allowed_origins:
        raise Forbidden("This request came from another website.")


async def own_interview(services: Services, person: dict[str, Any], interview: UUID) -> dict[str, Any]:
    row = await services.db.fetchrow(
        "SELECT * FROM interview WHERE id = $1 AND person_id = $2", interview, person["id"]
    )
    if row is None:
        raise AppError("NOT_FOUND", "This interview does not exist, or it belongs to somebody else.", 404)
    return dict(row)
