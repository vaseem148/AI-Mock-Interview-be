import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest
from candidate import Visit, ticket, visit
from conftest import WEB, Browser
from fakes import FakeEngine
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from jawab.demo import crowd
from jawab.room.gallery import CANDIDATE, HOST, INTERVIEWER
from jawab.services import Services
from jawab.speech.sound import from_pcm, to_pcm


class Watching:
    """The person who has invited the others, in front of the board."""

    def __init__(self, socket: ClientConnection) -> None:
        self.socket = socket
        self.messages: list[dict[str, Any]] = []
        self.sound: dict[bytes, bytes] = {CANDIDATE: b"", INTERVIEWER: b""}

    def feed(self, kind: str) -> list[dict[str, Any]]:
        return [m["m"] for m in self.messages if m["type"] == "feed" and m["m"]["type"] == kind]

    async def until(self, found: Callable[[], Any]) -> Any:
        async with asyncio.timeout(20):
            while not found():
                raw = await self.socket.recv()
                if isinstance(raw, bytes):
                    self.sound[raw[:2]] += raw[2:]
                else:
                    self.messages.append(json.loads(raw))
        return found()

    async def do(self, kind: str, **more: Any) -> None:
        await self.socket.send(json.dumps({"type": kind, **more}))


@asynccontextmanager
async def watching(address: str, b: Browser, group: str) -> AsyncIterator[Watching]:
    key = (await b.ok("POST", f"groups/{group}/ticket"))["ticket"]
    async with connect(f"{address}/api/watch?ticket={key}", max_size=None, origin=WEB) as socket:  # type: ignore[arg-type]
        yield Watching(socket)


async def make(b: Browser, **more: Any) -> dict[str, Any]:
    name = (await b.ok("POST", "groups", json={"title": "Backend class", "host": "Priya", "minutes": 5} | more))["id"]
    group: dict[str, Any] = await b.ok("GET", f"groups/{name}")
    return group


async def join(b: Browser, group: dict[str, Any], name: str) -> str:
    return str((await b.ok("POST", f"join/{group['code']}", json={"name": name}))["id"])


async def words_of(b: Browser, path: str) -> list[list[str]]:
    report = await b.ok("GET", path)
    return [[" ".join(w["t"] for w in t["words"]) for t in a["turns"]] for a in report["answers"]]


async def test_one_link_gives_everybody_the_same_questions(guest: Browser, stranger: Browser) -> None:
    group = await make(guest)
    seen = await stranger.ok("GET", f"join/{group['code']}")
    assert (seen["host"], seen["questions"]) == ("Priya", 2)
    assert "ask" not in str(seen), "the questions are not known before"
    first, second = await join(guest, group, "Arjun"), await join(stranger, group, "Sofia")
    assert await join(stranger, group, "Sofia again") == second, "the same link leads to the same interview"
    assert (await stranger.ok("GET", f"interviews/{second}"))["host"] == "Priya", "they know who listens"
    plans = [
        (await b.ok("POST", f"interviews/{i}/ticket"))["questions"] for b, i in ((guest, first), (stranger, second))
    ]
    assert plans == [2, 2]
    group = await guest.ok("GET", f"groups/{group['id']}")
    assert [c["candidate"] for c in group["candidates"]] == ["Arjun", "Sofia"]


async def test_a_closed_group_lets_nobody_in(guest: Browser, stranger: Browser) -> None:
    group = await make(guest)
    await guest.ok("PATCH", f"groups/{group['id']}", json={"open": False})
    answer = await stranger.post(f"/api/join/{group['code']}", json={"name": "Ben"})
    assert answer.json()["error"]["message"] == "Priya has closed this group."
    assert await stranger.code("GET", "join/wrongcode") == 404


async def test_a_group_belongs_to_the_person_who_made_it(address: str, guest: Browser, stranger: Browser) -> None:
    group = await make(guest)
    mine = await join(guest, group, "Me")
    for method, path in (
        ("GET", ""), ("PATCH", ""), ("DELETE", ""), ("POST", "/ticket"), ("GET", f"/interviews/{mine}"),
    ):  # fmt: skip
        assert await stranger.code(method, f"groups/{group['id']}{path}", json={"open": True}) == 404
    # The key to a room does not open the board, and the other way round.
    room = await ticket(guest, mine)
    board = (await guest.ok("POST", f"groups/{group['id']}/ticket"))["ticket"]
    for path, key in (("watch", room), ("room", board)):
        async with connect(f"{address}/api/{path}?ticket={key}", origin=WEB) as socket:  # type: ignore[arg-type]
            with pytest.raises(ConnectionClosed):
                await socket.recv()
            assert socket.close_code == 4401


async def test_the_host_sees_and_hears_and_the_candidate_is_told(
    address: str, guest: Browser, stranger: Browser, engine: FakeEngine
) -> None:
    group = await make(guest)
    interview = await join(stranger, group, "Sofia")
    async with watching(address, guest, group["id"]) as host:
        await host.do("open", id=interview)
        said = ["First I look at the plan.", {"type": "next"}, "And then I measure it again.", {"type": "next"}]
        talk = asyncio.create_task(visit(address, stranger, engine, interview, said))
        await host.until(lambda: host.messages[-1:] and host.messages[-1].get("now", {}).get("phase") == "over")
        seen: Visit = await talk
        assert seen.of("watched")[0]["by"] == ["Priya"]
        heard = " ".join(w["t"] for m in host.feed("words") for w in m.get("final", []))
        assert heard == "First I look at the plan. And then I measure it again."
        assert len(host.feed("question")[0]["points"]) > 0
        assert not seen.of("point"), "the candidate does not see what the host sees"
        assert seen.of("question")[0]["points"] == []
        assert len(await engine.words(from_pcm(host.sound[CANDIDATE]))) == 12
        assert host.sound[INTERVIEWER]
        now = [m["now"] for m in host.messages if m["type"] == "room"]
        assert now[-1] | {"pace": 0} == {
            "phase": "over", "no": 1, "of": 2, "ask": now[-1]["ask"], "made": 0, "points": now[-1]["points"], "words": 12, "pace": 0,
            "fillers": 0, "taken": "",
        }  # fmt: skip
    group = await guest.ok("GET", f"groups/{group['id']}")
    [sofia] = group["candidates"]
    assert sofia["status"] == "done"
    assert [a["q"] for a in sofia["answers"]] == [q["id"] for q in group["questions"]]
    path = f"groups/{group['id']}/interviews/{interview}"
    assert await words_of(guest, path) == [["First I look at the plan."], ["And then I measure it again."]]
    audio = (await guest.ok("GET", path))["answers"][0]["turns"][0]["audio"]
    assert await guest.code("GET", f"groups/{group['id']}/audio/{audio}") == 200
    assert await guest.code("GET", f"audio/{audio}") == 404, "it belongs to the candidate"

    await stranger.ok("DELETE", f"interviews/{interview}")
    assert (await guest.ok("GET", f"groups/{group['id']}"))["candidates"] == []
    assert await guest.code("GET", f"groups/{group['id']}/audio/{audio}") == 404


async def test_the_host_puts_in_a_question(address: str, guest: Browser, stranger: Browser, engine: FakeEngine) -> None:
    group = await make(guest)
    interview = await join(stranger, group, "Sofia")
    async with watching(address, guest, group["id"]) as host:
        await host.do("open", id=interview)
        await host.until(lambda: any(m["type"] == "board" for m in host.messages))
        lines = ["I built a shop.", "Three people.", {"type": "next"}, {"type": "next"}]
        talk = asyncio.create_task(visit(address, stranger, engine, interview, lines))
        await host.until(lambda: host.feed("words"))
        await host.do("ask", text="  How many were\nyou? ")
        seen: Visit = await talk
    asked = [m for m in seen.of("probe") if m.get("by")]
    assert [(m["ask"], m["by"]) for m in asked] == [("How many were you?", "Priya")]
    report = await stranger.ok("GET", f"interviews/{interview}")
    turns = report["answers"][0]["turns"]
    assert [(t["ask"], t.get("by")) for t in turns if t.get("by")] == [("How many were you?", "Priya")]


async def test_the_host_takes_over(address: str, guest: Browser, stranger: Browser, engine: FakeEngine) -> None:
    """Their own voice, a question of their own, one of the plan, and the end when they want it."""
    group = await make(guest)
    interview = await join(stranger, group, "Sofia")
    question = engine.voice("Why are you here?")
    async with watching(address, guest, group["id"]) as host:
        await host.do("open", id=interview)
        lines = ["Because I like databases.", "Since school.", "I am a developer."]
        talk = asyncio.create_task(visit(address, stranger, engine, interview, lines))
        await host.until(lambda: host.feed("watched"))
        await host.do("take")
        await host.until(lambda: {"type": "state", "state": "waiting"} in host.feed("state"))
        assert not host.feed("question"), "the interviewer leaves the questions to the host"
        await host.do("speak", new=True)
        for at in range(0, len(question), 3200):
            await host.socket.send(to_pcm(question[at : at + 3200]))
        await host.do("spoken")
        await host.until(lambda: host.feed("state")[-1]["state"] == "waiting" and host.feed("words"))
        await host.do("ask", text="Since when?")
        await host.until(lambda: host.feed("state")[-1]["state"] == "waiting" and len(host.feed("words")) > 1)
        await host.do("next")
        await host.until(lambda: host.feed("state")[-1]["state"] == "waiting" and len(host.feed("saved")) == 1)
        await host.until(
            lambda: host.feed("state")[-1]["state"] == "waiting" and "developer." in str(host.feed("words"))
        )
        await host.do("stop")
        await host.until(lambda: host.feed("end"))
        seen: Visit = await talk
    assert seen.of("voice")[0]["by"] == "Priya"
    assert seen.of("asked")[0]["ask"] == "Why are you here?"
    assert [w.text for w in await engine.words(from_pcm(seen.sound[HOST]))] == ["Why", "are", "you", "here?"]
    assert "Why are you here?" not in seen.said, "the interviewer does not say it again"
    assert "Since when?" in seen.said, "but they do when it was typed"
    assert seen.messages[-1]["type"] == "end"
    report = await stranger.ok("GET", f"interviews/{interview}")
    own, planned = report["answers"]
    assert (own["ask"], own["topic"], own["points"]) == ("Why are you here?", "Asked by Priya", [])
    assert own["score"]["total"] is None
    assert [t["by"] for t in own["turns"]] == ["Priya", "Priya"]
    assert planned["score"]["total"] is not None
    assert report["summary"]["score"] == planned["score"]["total"], "a question without points does not count"
    assert report["questions"] == 3


async def test_an_interview_of_only_own_questions_has_no_score(
    address: str, guest: Browser, stranger: Browser, engine: FakeEngine
) -> None:
    group = await make(guest)
    interview = await join(stranger, group, "Sofia")
    async with watching(address, guest, group["id"]) as host:
        await host.do("open", id=interview)
        talk = asyncio.create_task(visit(address, stranger, engine, interview, ["Because I like databases."]))
        await host.until(lambda: host.feed("watched"))
        await host.do("take")
        await host.until(lambda: host.feed("state"))
        await host.do("ask", text="Why are you here?")
        await host.until(lambda: host.feed("state")[-1]["state"] == "waiting" and host.feed("words"))
        await host.do("stop")
        await talk
    summary = (await stranger.ok("GET", f"interviews/{interview}"))["summary"]
    assert summary["score"] is None
    assert summary["headline"] == "A free conversation."


async def test_the_interviewer_goes_on_when_the_host_leaves(
    address: str, guest: Browser, stranger: Browser, engine: FakeEngine
) -> None:
    group = await make(guest)
    interview = await join(stranger, group, "Sofia")
    async with watching(address, guest, group["id"]) as host:
        await host.do("open", id=interview)
        talk = asyncio.create_task(visit(address, stranger, engine, interview, [{"type": "next"}, {"type": "next"}]))
        await host.until(lambda: host.feed("watched"))
        await host.do("take")
        await host.until(lambda: host.feed("state"))
    seen: Visit = await talk
    assert [m["by"] for m in seen.of("taken")] == ["Priya", ""]
    assert len(seen.of("question")) == 2


async def test_a_deleted_group_leaves_the_interviews_to_the_candidates(
    address: str, guest: Browser, stranger: Browser, engine: FakeEngine
) -> None:
    group = await make(guest)
    interview = await join(stranger, group, "Sofia")
    async with watching(address, guest, group["id"]) as host:
        await host.until(lambda: host.messages)
        await guest.ok("DELETE", f"groups/{group['id']}")
        with pytest.raises(ConnectionClosed):
            await host.until(lambda: False)
    await visit(address, stranger, engine, interview, [{"type": "next"}, {"type": "next"}])
    assert (await stranger.ok("GET", f"interviews/{interview}"))["status"] == "done"


async def test_four_samples_fill_a_group(
    address: str, guest: Browser, engine: FakeEngine, services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = asyncio.sleep
    monkeypatch.setattr(crowd.asyncio, "sleep", lambda _: rest(0))
    group = (await guest.ok("POST", "groups/sample"))["id"]
    async with watching(address, guest, group) as host:
        amira = (await guest.ok("GET", f"groups/{group}"))["candidates"][3]
        assert amira["candidate"] == "Amira"
        await host.do("open", id=amira["id"])
        await host.until(lambda: host.feed("words"))
        await host.do("ask", text="Do you like cats?")
        await host.until(lambda: host.feed("end"))
        said = " ".join(w["t"] for m in host.feed("words") for w in m.get("final", []))
        assert "recording" in said
        assert host.sound[CANDIDATE]
    async with asyncio.timeout(20):
        while services.gallery.seats:
            await rest(0.05)
    found = (await guest.ok("GET", f"groups/{group}"))["candidates"]
    assert [c["candidate"] for c in found] == ["Arjun", "Sofia", "Ben", "Amira"]
    assert all(c["status"] == "done" and len(c["answers"]) == 2 for c in found)
    scores = {c["candidate"]: c["summary"]["score"] for c in found}
    assert scores["Amira"] > scores["Sofia"] > scores["Ben"]

    again = (await guest.ok("POST", "groups/sample"))["id"]
    assert [g["id"] for g in await guest.ok("GET", "groups")] == [again]
    assert await services.db.fetchval("SELECT count(*) FROM person WHERE name = 'Amira'") == 1
    await guest.ok("DELETE", f"groups/{again}")


async def test_a_question_that_is_taken_back_changes_nothing(
    address: str, guest: Browser, stranger: Browser, engine: FakeEngine
) -> None:
    group = await make(guest)
    interview = await join(stranger, group, "Sofia")
    async with watching(address, guest, group["id"]) as host:
        await host.do("open", id=interview)
        lines = [0.2, "I am a developer.", {"type": "next"}, {"type": "next"}]
        talk = asyncio.create_task(visit(address, stranger, engine, interview, lines))
        await host.until(lambda: {"type": "state", "state": "listening"} in host.feed("state"))
        await host.do("speak", new=False)
        await host.until(lambda: host.feed("voice"))
        await host.do("unsaid")
        seen: Visit = await talk
    first = seen.of("question")[0]["ask"]
    assert seen.said.count(first) == 2, "the interviewer asks once more, because they were interrupted"
    report = await stranger.ok("GET", f"interviews/{interview}")
    assert [t.get("by") for a in report["answers"] for t in a["turns"]].count("Priya") == 0
    assert report["answers"][0]["turns"][0]["words"][-1]["t"] == "developer."
