import pytest
from conftest import Browser, browser
from fastapi import FastAPI

ACCOUNT = {"name": "Asha", "email": "asha@example.org", "password": "a long password"}


async def test_an_account_keeps_what_the_guest_did(guest: Browser, app: FastAPI) -> None:
    mine = [i["id"] for i in await guest.ok("GET", "interviews")]
    me = await guest.ok("POST", "account", json=ACCOUNT)
    assert not me["guest"]
    assert me["expiresAt"] is None
    async with browser(app) as elsewhere:
        await elsewhere.ok("POST", "sign-in", json={"email": "ASHA@example.org", "password": ACCOUNT["password"]})
        assert [i["id"] for i in await elsewhere.ok("GET", "interviews")] == mine


async def test_sign_in_does_not_say_which_half_was_wrong(guest: Browser, app: FastAPI) -> None:
    await guest.ok("POST", "account", json=ACCOUNT)
    async with browser(app) as b:
        wrong = await b.post("/api/sign-in", json={"email": ACCOUNT["email"], "password": "not this one"})
        unknown = await b.post("/api/sign-in", json={"email": "who@example.org", "password": "not this one"})
        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json() == unknown.json()
        assert await b.code("POST", "account", json=ACCOUNT) == 409


async def test_signing_out_ends_the_session_on_the_server(guest: Browser) -> None:
    key = guest.cookies["jawab"]
    await guest.ok("POST", "sign-out")
    assert await guest.code("GET", "me", headers={"cookie": f"jawab={key}"}) == 401


async def test_nobody_reaches_what_belongs_to_somebody_else(guest: Browser, stranger: Browser) -> None:
    name = (await guest.ok("GET", "interviews"))[0]["id"]
    report = await guest.ok("GET", f"interviews/{name}")
    answer, spot = report["answers"][0], report["spots"][0]["id"]
    story = (await guest.ok("POST", "stories", json={"title": "The outage"}))["id"]
    question = (await guest.ok("POST", "questions", json={"ask": "What is a good test?"}))["id"]
    paper = (await guest.ok("POST", "papers", data={"kind": "cv", "text": "I led a team of five people. " * 5}))[0][
        "id"
    ]
    attempts = [
        ("GET", f"interviews/{name}", None), ("DELETE", f"interviews/{name}", None), ("POST", f"interviews/{name}/ticket", None),
        ("POST", f"interviews/{name}/finish", None), ("PUT", f"interviews/{name}/share", None), ("DELETE", f"interviews/{name}/share", None),
        ("PUT", f"answers/{answer['id']}/points/0", {"covered": False}), ("GET", f"audio/{answer['turns'][0]['audio']}", None),
        ("POST", f"spots/{spot}/retake", None), ("DELETE", f"spots/{spot}", None), ("PUT", f"stories/{story}", {"title": "Mine now"}),
        ("POST", "interviews", {"kind": "single", "question": question}),
    ]  # fmt: skip
    for method, path, body in attempts:
        assert await stranger.code(method, path, json=body) == 404, f"{method} {path}"
    for path in (f"stories/{story}", f"questions/{question}", f"papers/{paper}"):
        await stranger.ok("DELETE", path)
    assert (await guest.ok("GET", "stories"))["stories"][0]["title"] == "The outage"
    assert (await guest.ok("GET", "questions"))["own"][0]["id"] == question
    assert (await guest.ok("GET", "papers"))[0]["id"] == paper


@pytest.mark.parametrize("path", ["me", "interviews", "spots", "stories", "papers", "questions", "me/export"])
async def test_without_a_cookie_there_is_nothing(app: FastAPI, path: str) -> None:
    async with browser(app) as b:
        assert await b.code("GET", path) == 401


async def test_other_websites_cannot_act_for_somebody(guest: Browser) -> None:
    assert await guest.code("POST", "interviews", json={}, headers={"origin": "https://evil.example"}) == 403
    assert await guest.code("DELETE", "me", headers={"origin": "null"}) == 403


async def test_everything_can_be_taken_along_and_forgotten(guest: Browser, app: FastAPI) -> None:
    await guest.ok("POST", "account", json=ACCOUNT)
    export = await guest.ok("GET", "me/export")
    assert len(export["interview"]) == 3
    assert "password" not in str(export)
    assert await guest.code("DELETE", "me", json={"password": "wrong"}) == 403
    response = await guest.request("DELETE", "/api/me", json={"password": ACCOUNT["password"]})
    assert response.status_code == 204
    db = app.state.services.db
    for table in ("person", "session", "interview", "answer", "audio", "spot"):
        assert await db.fetchval(f"SELECT count(*) FROM {table}") == 0, table


async def test_a_guest_whose_time_is_over_is_gone(guest: Browser, app: FastAPI) -> None:
    await app.state.services.db.execute("UPDATE person SET expires_at = now() - interval '1 minute'")
    assert await guest.code("GET", "me") == 401
