from typing import Any

import pytest
from candidate import ticket, visit
from conftest import WEB, Browser
from fakes import FakeEngine
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from jawab.bank import find, interviewer
from jawab.services import Services

Q = find("be-slow-query")
assert Q
FIRST = "I read the query plan first. Then I add an index on the customer."
SECOND = "Every insert gets slower."


async def single(b: Browser, **more: Any) -> str:
    body = {"kind": "single", "question": "be-slow-query", "interviewer": "meera"} | more
    return str((await b.ok("POST", "interviews", json=body))["id"])


@pytest.fixture
def believed(engine: FakeEngine) -> FakeEngine:
    assert Q
    for point, words in zip(Q.points, ["query plan first", "add an index", "insert gets slower"], strict=False):
        engine.true[point.claim] = words
    return engine


async def test_an_interview_from_the_question_to_the_report(address: str, guest: Browser, believed: FakeEngine) -> None:
    assert Q
    name = await single(guest)
    seen = await visit(address, guest, believed, name, [FIRST, SECOND])
    assert seen.said[0] == Q.ask
    assert Q.points[2].probe in seen.said, "the first point that is missing is asked for"
    assert seen.messages[-1]["type"] == "end"
    assert seen.code == 1000

    report = await guest.ok("GET", f"interviews/{name}")
    [answer] = report["answers"]
    assert report["status"] == "done"
    assert [" ".join(w["t"] for w in t["words"]) for t in answer["turns"]] == [FIRST, SECOND]
    made = [(p["covered"], p["helped"]) for p in answer["points"]]
    assert made[:3] == [(True, False), (True, False), (True, True)]
    words = [w["t"] for t in answer["turns"] for w in t["words"]]
    third = answer["points"][2]
    assert "insert gets slower." in " ".join(words[third["from"] : third["to"] + 1])
    sound = await guest.get(f"/api/audio/{answer['turns'][0]['audio']}")
    assert sound.headers["content-type"] == "audio/mpeg"


async def test_words_arrive_with_their_loudness_and_length(address: str, guest: Browser, believed: FakeEngine) -> None:
    seen = await visit(address, guest, believed, await single(guest), [FIRST, SECOND])
    final = [w for m in seen.of("words") for w in m.get("final", [])]
    assert " ".join(w["t"] for w in final) == f"{FIRST} {SECOND}"
    assert all({"t", "v", "w"} <= w.keys() for w in final)


async def test_the_coach_ticks_off_points_and_a_real_interviewer_does_not(
    address: str, guest: Browser, believed: FakeEngine
) -> None:
    alone = await visit(address, guest, believed, await single(guest), [FIRST, SECOND])
    assert not alone.of("point")
    assert alone.of("question")[0]["points"] == []
    coached = await visit(address, guest, believed, await single(guest, coach=True), [FIRST, SECOND])
    assert {m["n"] for m in coached.of("point")} >= {0, 1}
    assert len(coached.of("question")[0]["points"]) == 5


async def test_a_pause_for_thought_does_not_end_the_turn(address: str, guest: Browser, engine: FakeEngine) -> None:
    from candidate import send, silence

    async with connect(f"{address}/api/room?ticket={await ticket(guest, await single(guest))}", origin=WEB) as room:  # type: ignore[arg-type]
        import json

        finals: list[str] = []
        async for raw in room:
            if isinstance(raw, bytes):
                await room.send(json.dumps({"type": "played", "id": 1}))
                continue
            m = json.loads(raw)
            finals += [w["t"] for w in m.get("final", [])]
            if m["type"] == "state" and m["state"] == "listening":
                await send(room, engine.voice("I would start with the"))
                await send(room, silence(2.5))
                await send(room, engine.voice("query plan."))
                await send(room, silence(3))
            if m["type"] == "state" and m["state"] == "thinking":
                break
    assert " ".join(finals) == "I would start with the query plan."


async def test_whoever_was_only_thinking_can_go_on(
    address: str, guest: Browser, believed: FakeEngine, services: Services
) -> None:
    assert Q
    believed.slow = 0.4
    before = await services.db.fetchval("SELECT count(*) FROM audio")
    name = await single(guest)
    first, rest = FIRST.split(" Then ")
    seen = await visit(address, guest, believed, name, [first, SECOND], late=[f"Then {rest}"])
    assert ["more" in m for m in seen.of("state") if m["state"] == "listening"] == [False, True, False]
    [answer] = (await guest.ok("GET", f"interviews/{name}"))["answers"]
    assert [" ".join(w["t"] for w in t["words"]) for t in answer["turns"]] == [FIRST, SECOND]
    assert await services.db.fetchval("SELECT count(*) FROM audio") == before + 2, "the first version is not kept"


async def test_asking_for_the_question_again_is_not_an_answer(
    address: str, guest: Browser, believed: FakeEngine
) -> None:
    assert Q
    name = await single(guest)
    seen = await visit(address, guest, believed, name, ["Can you repeat that?", {"type": "repeat"}, FIRST, SECOND])
    assert seen.said.count(Q.ask) == 3
    report = await guest.ok("GET", f"interviews/{name}")
    assert report["answers"][0]["turns"][0]["words"][0]["t"] == "I"


async def test_silence_gets_help_and_then_the_next_question(address: str, guest: Browser, engine: FakeEngine) -> None:
    name = await single(guest)
    seen = await visit(address, guest, engine, name, [20, 20])
    assert any("repeat the question" in line for line in seen.said)
    report = await guest.ok("GET", f"interviews/{name}")
    assert report["summary"]["score"] == 0
    assert report["summary"]["headline"] == "There was nothing to hear."


async def test_answers_can_be_typed(address: str, guest: Browser, believed: FakeEngine) -> None:
    name = await single(guest)
    lines = [{"type": "text", "text": FIRST}, {"type": "text", "text": SECOND}]
    await visit(address, guest, believed, name, lines)
    [answer] = (await guest.ok("GET", f"interviews/{name}"))["answers"]
    assert answer["turns"][0]["typed"]
    assert answer["turns"][0]["audio"] is None
    assert answer["score"]["content"] > 0
    assert "fast" not in {f["kind"] for f in answer["findings"]}


async def test_nobody_loses_an_answer_when_the_line_drops(address: str, guest: Browser, engine: FakeEngine) -> None:
    body = {"kind": "interview", "minutes": 5, "interviewer": "lena"}
    name = str((await guest.ok("POST", "interviews", json=body))["id"])
    before = await visit(address, guest, engine, name, [{"type": "next"}], stay=False)
    assert before.said[0] == interviewer("lena").hello
    assert len(before.of("saved")) == 1
    after = await visit(address, guest, engine, name, [{"type": "next"}])
    assert after.said[0] == "Good, you are back. Let's go on."
    assert after.of("question")[0]["no"] == 1
    report = await guest.ok("GET", f"interviews/{name}")
    assert [a["no"] for a in report["answers"]] == [0, 1]


async def test_a_ticket_opens_one_door_once(
    address: str, guest: Browser, stranger: Browser, engine: FakeEngine
) -> None:
    name = await single(guest)
    assert await stranger.code("POST", f"interviews/{name}/ticket") == 404
    key = await ticket(guest, name)
    async with connect(f"{address}/api/room?ticket={key}", origin=WEB) as first:  # type: ignore[arg-type]
        await first.recv()
        async with connect(f"{address}/api/room?ticket={key}", origin=WEB) as again:  # type: ignore[arg-type]
            with pytest.raises(ConnectionClosed):
                await again.recv()
            assert again.close_code == 4401
        async with connect(f"{address}/api/room?ticket={await ticket(guest, name)}", origin=WEB) as twice:  # type: ignore[arg-type]
            with pytest.raises(ConnectionClosed):
                await twice.recv()
            assert twice.close_code == 4409


async def test_other_websites_cannot_open_the_room(address: str, guest: Browser) -> None:
    key = await ticket(guest, await single(guest))
    with pytest.raises(InvalidStatus):
        await connect(f"{address}/api/room?ticket={key}", origin="https://evil.example")  # type: ignore[arg-type]


async def test_a_full_house_says_so(address: str, guest: Browser, services: Services) -> None:
    services.rooms |= {"a", "b"}
    try:
        async with connect(f"{address}/api/room?ticket={await ticket(guest, await single(guest))}", origin=WEB) as room:  # type: ignore[arg-type]
            with pytest.raises(ConnectionClosed):
                await room.recv()
            assert room.close_code == 4429
    finally:
        services.rooms -= {"a", "b"}


async def test_a_good_retake_moves_the_spot_and_a_bad_one_brings_it_back(
    address: str, guest: Browser, engine: FakeEngine, services: Services
) -> None:
    assert Q
    name = await single(guest)
    await visit(address, guest, engine, name, ["I do not know that at all.", "No idea."])
    spot = next(s for s in await guest.ok("GET", "spots") if s["interview_id"] == name and s["kind"] == "points")
    strong = "A. ".join(f"point{n}" for n in range(5)) + "."
    for n, point in enumerate(Q.points):
        engine.true[point.claim] = f"point{n}"
    for step in (1, 2, 3, 4):
        take = (await guest.ok("POST", f"spots/{spot['id']}/retake"))["id"]
        seen = await visit(address, guest, engine, take, [strong])
        assert not seen.of("probe"), "a retake has to work without help"
        report = await guest.ok("GET", f"interviews/{take}")
        assert report["passed"]
        assert report["before"]["score"]["total"] < report["answers"][0]["score"]["total"]
        assert report["spot"]["step"] == step
    assert report["spot"]["closed_at"]

    await services.db.execute("UPDATE spot SET closed_at = NULL, step = 2 WHERE id = $1::text::uuid", spot["id"])
    take = (await guest.ok("POST", f"spots/{spot['id']}/retake"))["id"]
    await visit(address, guest, engine, take, ["I still do not know."])
    report = await guest.ok("GET", f"interviews/{take}")
    assert not report["passed"]
    assert report["spot"]["step"] == 0
