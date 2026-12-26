"""Hold interviews with a synthetic candidate, over real WebSockets, at the speed of real speech.

Start the server first, then: uv run python scripts/talk.py [--rooms 4]
It prints how long the candidates wait after their last word, and with one room everything that happens in it.
"""

import argparse
import asyncio
import json
import statistics
import time
from itertools import cycle

import httpx
import numpy as np
from websockets.asyncio.client import connect

from jawab.bank import find
from jawab.core.config import ROOT
from jawab.speech.engine import VOICE_RATE, LocalEngine
from jawab.speech.sound import Sound, resample, to_pcm

BLOCK = 1600  # 100 ms
APART = 2.3  # seconds between two candidates, so that they do not all stop talking at once
SAID = {
    "first": "Um, so first I would run explain on it, to see what it is doing. And, uh, mostly it scans the whole table, so I add an index on the customer and the date.",
    "second": "An index makes every insert slower, because it has to be written too.",
}


async def candidate(args: argparse.Namespace, sounds: dict[str, Sound], *, loud: bool) -> list[float]:
    """One interview from the first question to the report. The result: every wait, in seconds."""
    waits: list[float] = []
    async with httpx.AsyncClient(base_url=args.url, timeout=30) as web:
        await web.post("/api/guest")
        body = {"kind": "single", "question": args.question, "interviewer": args.interviewer, "coach": True}
        interview = (await web.post("/api/interviews", json=body)).json()["id"]
        ticket = (await web.post(f"/api/interviews/{interview}/ticket")).json()["ticket"]
        queue: list[Sound] = []
        ended = 0.0
        began = time.monotonic()
        texts = cycle(["first", "second"])

        async with connect(args.url.replace("http", "ws") + f"/api/room?ticket={ticket}", max_size=None) as room:

            async def microphone() -> None:
                nonlocal ended
                noise = np.random.default_rng(1)
                due = time.monotonic()
                while True:
                    speaking = bool(queue)
                    block = queue.pop(0) if queue else noise.normal(0, 0.0008, BLOCK).astype(np.float32)
                    if speaking and not queue:
                        ended = time.monotonic()
                    await room.send(to_pcm(block))
                    due += BLOCK / 16_000
                    await asyncio.sleep(max(0, due - time.monotonic()))

            sending = asyncio.create_task(microphone())
            try:
                async for raw in room:
                    if isinstance(raw, bytes):
                        continue
                    m = json.loads(raw)
                    m.pop("mouth", None)
                    if loud:
                        print(f"{time.monotonic() - began:6.2f}  {json.dumps(m, ensure_ascii=False)[:230]}")
                    if m["type"] == "say":
                        if ended:
                            waits.append(time.monotonic() - ended)
                            ended = 0
                        asyncio.get_running_loop().call_later(
                            m["seconds"],
                            lambda i=m["id"]: asyncio.create_task(room.send(json.dumps({"type": "played", "id": i}))),
                        )
                    elif m["type"] == "state" and m["state"] == "listening":
                        sound = sounds[next(texts)]
                        queue += [np.zeros(BLOCK, np.float32)] * 5
                        queue += [
                            np.pad(sound[i : i + BLOCK], (0, max(0, BLOCK - len(sound[i : i + BLOCK]))))
                            for i in range(0, len(sound), BLOCK)
                        ]
                    elif m["type"] == "end":
                        break
            finally:
                sending.cancel()
        if loud:
            show((await web.get(f"/api/interviews/{interview}")).json())
    return waits


def show(report: dict) -> None:
    print(json.dumps(report["summary"], indent=1))
    for a in report["answers"]:
        print(a["score"], [(p["say"], p["covered"], p["helped"]) for p in a["points"]])
        print([f["title"] for f in a["findings"]], a["measures"])
        print([t["ask"] for t in a["turns"]], " ".join(w["t"] for t in a["turns"] for w in t["words"]))
    print([s["title"] for s in report["spots"]])


async def main() -> None:
    options = argparse.ArgumentParser()
    options.add_argument("--url", default="http://127.0.0.1:4022")
    options.add_argument("--question", default="be-slow-query")
    options.add_argument("--interviewer", default="meera")
    options.add_argument("--voice", type=int, default=7)
    options.add_argument("--rooms", type=int, default=1)
    args = options.parse_args()
    assert find(args.question), args.question
    engine = LocalEngine(ROOT / ".cache" / "models", 2)
    engine._load()
    engine.state = "ready"
    sounds = {k: resample(await engine.speak(t, args.voice), VOICE_RATE, 16_000) for k, t in SAID.items()}

    async def later(n: int) -> list[float]:
        await asyncio.sleep(n * APART)
        return await candidate(args, sounds, loud=args.rooms == 1)

    waits = [w for part in await asyncio.gather(*map(later, range(args.rooms))) for w in part]
    print(
        f"{args.rooms} at the same time, {args.interviewer}: {len(waits)} waits after the last word, "
        f"{min(waits):.1f} to {max(waits):.1f} s, median {statistics.median(waits):.1f} s"
    )


if __name__ == "__main__":
    asyncio.run(main())
