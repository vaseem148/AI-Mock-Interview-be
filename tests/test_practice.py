from typing import Any

from conftest import Browser, browser
from fastapi import FastAPI

from jawab.bank import bank


async def sample(b: Browser) -> dict[str, Any]:
    rows = await b.ok("GET", "interviews")
    found: dict[str, Any] = await b.ok("GET", f"interviews/{rows[0]['id']}")
    return found


async def test_a_guest_finds_two_interviews_and_what_to_do_again(guest: Browser) -> None:
    rows = await guest.ok("GET", "interviews")
    assert [r["sample"] for r in rows] == [True, True]
    assert rows[0]["summary"]["score"] > rows[1]["summary"]["score"]
    assert await guest.ok("GET", "spots")


async def test_an_interview_has_the_right_length_and_no_question_twice(guest: Browser, app: FastAPI) -> None:
    db = app.state.services.db
    for minutes, count in ((5, 2), (10, 4), (20, 7), (30, 10)):
        made = await guest.ok("POST", "interviews", json={"track": "data", "minutes": minutes})
        plan = await db.fetchval("SELECT plan FROM interview WHERE id = $1::text::uuid", made["id"])
        names = [q["id"] for q in plan]
        assert len(names) == count
        assert len(set(names)) == count
        assert (names[0] == "st-intro") == (count >= 4)


async def test_questions_about_the_cv_are_mixed_in(guest: Browser, app: FastAPI) -> None:
    cv = "Backend developer at a shop, 2022 to 2025\n- Improved the performance of the checkout service\n- Led a team of three people\n- Migrated the monolith to PostgreSQL and Docker"
    papers = await guest.ok("POST", "papers", data={"kind": "cv", "text": cv})
    asked = [q["ask"] for p in papers for q in p["questions"]]
    assert asked
    made = await guest.ok("POST", "interviews", json={"minutes": 20})
    plan = await app.state.services.db.fetchval("SELECT plan FROM interview WHERE id = $1::text::uuid", made["id"])
    assert any(q["kind"] == "paper" and q["ask"] in asked for q in plan)


async def test_the_person_has_the_last_word_about_a_point(guest: Browser) -> None:
    report = await sample(guest)
    answer = next(a for a in report["answers"] if any(not p["covered"] for p in a["points"]))
    n = next(i for i, p in enumerate(answer["points"]) if not p["covered"])
    after = await guest.ok("PUT", f"answers/{answer['id']}/points/{n}", json={"covered": True})
    assert after["score"]["total"] > answer["score"]["total"]
    assert after["points"][n]["overruled"]
    again = await guest.ok("GET", f"interviews/{report['id']}")
    assert again["summary"] == after["summary"]
    assert await guest.code("PUT", f"answers/{answer['id']}/points/99", json={"covered": True}) == 404


async def test_a_player_can_jump_into_a_recording(guest: Browser) -> None:
    audio = (await sample(guest))["answers"][0]["turns"][0]["audio"]
    whole = (await guest.get(f"/api/audio/{audio}")).content
    part = await guest.get(f"/api/audio/{audio}", headers={"range": "bytes=100-199"})
    assert part.status_code == 206
    assert part.content == whole[100:200]
    assert part.headers["content-range"] == f"bytes 100-199/{len(whole)}"
    tail = await guest.get(f"/api/audio/{audio}", headers={"range": "bytes=-50"})
    assert tail.content == whole[-50:]
    assert await guest.code("GET", f"audio/{audio}", headers={"range": f"bytes={len(whole)}-"}) == 416


async def test_sharing_shows_one_report_and_ends_when_it_is_stopped(app: FastAPI, guest: Browser) -> None:
    report = await sample(guest)
    first = (await guest.ok("PUT", f"interviews/{report['id']}/share"))["url"].rsplit("/", 1)[1]
    async with browser(app) as friend:
        shown = await friend.ok("GET", f"shared/{first}")
        assert shown["id"] == report["id"]
        assert "spots" not in shown
        answer = shown["answers"][1]
        assert await friend.code("GET", f"shared/{first}/audio/{answer['turns'][0]['audio']}") == 200
        note = {"answer": answer["id"], "turn": 0, "at": 3.5, "author": "Sam", "body": "Say the number here."}
        await friend.ok("POST", f"shared/{first}/comments", json=note)
        assert (await guest.ok("GET", f"interviews/{report['id']}"))["comments"][0]["body"] == note["body"]

        other = (await guest.ok("GET", "interviews"))[1]["id"]
        foreign = (await guest.ok("GET", f"interviews/{other}"))["answers"][0]
        assert await friend.code("GET", f"shared/{first}/audio/{foreign['turns'][0]['audio']}") == 404
        assert await friend.code("POST", f"shared/{first}/comments", json=note | {"answer": foreign["id"]}) == 404

        second = (await guest.ok("PUT", f"interviews/{report['id']}/share"))["url"].rsplit("/", 1)[1]
        assert await friend.code("GET", f"shared/{first}") == 404
        await guest.ok("DELETE", f"interviews/{report['id']}/share")
        assert await friend.code("GET", f"shared/{second}") == 404


async def test_deleting_an_interview_deletes_its_recordings(guest: Browser, app: FastAPI) -> None:
    db = app.state.services.db
    before = await db.fetchval("SELECT count(*) FROM audio")
    report = await sample(guest)
    turns = sum(1 for a in report["answers"] for t in a["turns"] if t["audio"])
    await guest.ok("DELETE", f"interviews/{report['id']}")
    assert await db.fetchval("SELECT count(*) FROM audio") == before - turns


async def test_leaving_before_the_first_answer_leaves_nothing(guest: Browser) -> None:
    name = (await guest.ok("POST", "interviews", json={}))["id"]
    assert (await guest.ok("POST", f"interviews/{name}/finish"))["id"] is None
    assert await guest.code("GET", f"interviews/{name}") == 404


async def test_an_own_question_can_be_asked(guest: Browser, app: FastAPI) -> None:
    body = {"ask": "How would you explain DNS to a child?", "points": ["Compares it with a phone book"]}
    name = (await guest.ok("POST", "questions", json=body))["id"]
    made = await guest.ok("POST", "interviews", json={"kind": "single", "question": name})
    plan = await app.state.services.db.fetchval("SELECT plan FROM interview WHERE id = $1::text::uuid", made["id"])
    assert plan[0]["ask"] == body["ask"]


def test_every_question_in_the_bank_is_complete() -> None:
    names = [q.id for group in bank().values() for q in group]
    assert len(names) == len(set(names)) >= 50
    for group in bank().values():
        for q in group:
            assert 3 <= len(q.points) <= 6, q.id
            assert q.strong, q.id
            for p in q.points:
                assert p.claim.endswith("."), p.claim
                assert p.probe.endswith(("?", ".")), p.probe
                assert len(p.hear) >= 3, p.say
