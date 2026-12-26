"""What every guest finds: two interviews, a weak answer that was done again, and two stories. All of it is a sample."""

import gzip
import json
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any
from uuid import UUID

from jawab.core.config import ROOT
from jawab.core.db import Database
from jawab.review.report import STEPS

FOLDER = ROOT / "demo"

STORIES = [
    (
        "Two bugs and a Friday (sample)",
        "Spring, a small online shop. My manager wanted to launch the new checkout on a Friday, because a customer had waited for three weeks.",
        "I had built half of it, and I knew that two bugs were still open.",
        "I asked for ten minutes and showed both bugs on my screen. I suggested to launch the half without them on Friday, and the rest on Monday.",
        "He agreed. Nobody worked on the weekend, and the second half was live on Monday at ten.",
        ["Disagreement", "Priorities"],
    ),
    (
        "The setting I did not test (sample)",
        "Our shop was down for half a day, on a Friday.",
        "I had changed the configuration, so finding the reason was my job.",
        "I took the change back, wrote to the customers, and then wrote a test that starts the shop with every new configuration.",
        "It has caught two mistakes since then, one of them mine.",
        ["Failure"],
    ),
]


@lru_cache(maxsize=1)
def sample() -> list[dict[str, Any]]:
    file = FOLDER / "sample.json.gz"
    if not file.exists():
        return []
    found: list[dict[str, Any]] = json.loads(gzip.decompress(file.read_bytes()))
    return found


async def give(db: Database, person: UUID) -> None:
    async with db.transaction() as conn:
        spots: list[list[UUID]] = []
        for interview in sample():
            when = datetime.now(UTC) - timedelta(days=interview["days_ago"])
            spot = None
            if "again" in interview:
                n, k = interview["again"]
                spot = spots[n][k]
                step = int(interview["passed"])
                due = when + timedelta(days=STEPS[0] if step else 1)
                await conn.execute("UPDATE spot SET step = $2, due_at = $3 WHERE id = $1", spot, step, due)
            made = await conn.fetchval(
                """INSERT INTO interview (person_id, kind, track, title, interviewer, plan, status, summary, sample, created_at, ended_at, spot_id)
                   VALUES ($1, $2, $3, $4, $5, $6, 'done', $7, true, $8, $8, $9) RETURNING id""",
                person, "retake" if spot else "interview", interview["track"], interview["title"], interview["interviewer"],
                interview["plan"], interview["summary"], when, spot,
            )  # fmt: skip
            ids = []
            for a in interview["answers"]:
                turns = []
                for turn in a["turns"]:
                    data = (FOLDER / "audio" / turn["audio"]).read_bytes()
                    audio = await conn.fetchval(
                        "INSERT INTO audio (person_id, seconds, data) VALUES ($1, $2, $3) RETURNING id",
                        person,
                        turn["measures"]["seconds"],
                        data,
                    )
                    turns.append(turn | {"audio": str(audio)})
                ids.append(await conn.fetchval(
                    """INSERT INTO answer (interview_id, no, question, turns, points, findings, measures, score)
                       VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING id""",
                    made, a["no"], a["question"], turns, a["points"], a["findings"], a["measures"], a["score"],
                ))  # fmt: skip
            spots.append([
                await conn.fetchval(
                    "INSERT INTO spot (person_id, answer_id, kind, title, detail, points) VALUES ($1, $2, $3, $4, $5, $6) RETURNING id",
                    person, ids[s["answer"]], s["kind"], s["title"], s["detail"], s["points"],
                )
                for s in interview["spots"]
            ])  # fmt: skip
        await conn.executemany(
            """INSERT INTO story (person_id, title, situation, task, action, result, skills)
               VALUES ($1, $2, $3, $4, $5, $6, $7)""",
            [(person, *story) for story in STORIES],
        )
