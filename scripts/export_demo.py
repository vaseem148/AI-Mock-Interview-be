"""Write the scene of the web app's start page: a question, a weak answer from the sample with its report, and the
second try a week later. And one line of every interviewer, so that their voices can be heard there.

uv run python scripts/export_demo.py ../jawab-web
"""

import asyncio
import gzip
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from jawab.bank import INTERVIEWERS, Interviewer, interviewer
from jawab.core.config import get_settings
from jawab.room.voicebox import Line, VoiceBox
from jawab.speech.engine import LocalEngine
from jawab.speech.sound import from_pcm, to_mp3

SAMPLE = Path("demo")


def shown(answer: dict[str, Any], who: str) -> dict[str, Any]:
    q = answer["question"]
    turns = [t | {"audio": f"/demo/{t['audio']}" if t["audio"] else None} for t in answer["turns"]]
    return {
        "id": f"{who}-{answer['no']}", "no": answer["no"], "ask": q["ask"], "topic": q["topic"], "kind": q["kind"],
        "strong": q["strong"], "source": q["source"], "skill": q["skill"], "turns": turns, "points": answer["points"],
        "findings": answer["findings"], "measures": answer["measures"], "score": answer["score"], "note": None,
    }  # fmt: skip


async def main(web: Path) -> None:
    with gzip.open(SAMPLE / "sample.json.gz") as f:
        first, _, again = json.load(f)
    settings = get_settings()
    engine = LocalEngine(settings.models_dir, settings.threads)
    await engine.prepare()
    box, daniel = VoiceBox(engine, None), interviewer("daniel")
    files = web / "static" / "demo"
    files.mkdir(parents=True, exist_ok=True)

    async def say(name: str, text: str, who: Interviewer = daniel) -> dict[str, Any]:
        line: Line = await box.line(text, who)
        (files / f"{name}.mp3").write_bytes(to_mp3(from_pcm(line.pcm).astype(np.float32), 24_000))
        return {"text": text, "audio": f"/demo/{name}.mp3", "seconds": round(line.seconds, 2), "mouth": line.mouth}

    slow = first["answers"][1]
    scene = {
        "interviewer": "daniel",
        "question": await say("question", slow["question"]["ask"]),
        "heard": await say("heard", "Got it."),
        "probe": await say("probe", slow["turns"][1]["ask"]),
        "answer": shown(slow, "daniel"),
        "after": shown(again["answers"][0], "daniel"),
        "hello": {i.id: await say(f"hello-{i.id}", i.hello, i) for i in INTERVIEWERS},
    }
    engine.close()
    for part in ("answer", "after"):
        for turn in scene[part]["turns"]:
            shutil.copy(SAMPLE / "audio" / Path(turn["audio"]).name, files)
    out = web / "src" / "lib" / "demo" / "scene.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scene, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
    print(f"{out}: {out.stat().st_size / 1000:.0f} kB")


asyncio.run(main(Path(sys.argv[1])))
