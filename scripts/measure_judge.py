"""How often does the judge agree with a person? `uv run python scripts/measure_judge.py [dev|heldout] [--tune]`"""

import asyncio
import sys

import yaml

from jawab.bank import find
from jawab.core.config import ROOT
from jawab.review import coverage
from jawab.speech.engine import LocalEngine


async def main() -> None:
    name = next((a for a in sys.argv[1:] if not a.startswith("-")), "heldout")
    engine = LocalEngine(ROOT / ".cache" / "models")
    engine._load()
    engine.state = "ready"
    cases = yaml.safe_load((ROOT / "evals" / "judge" / f"{name}.yaml").read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        question = find(case["q"])
        assert question, case["q"]
        words = case["says"].split()
        texts = [s.text for s in coverage.windows(words)]
        values = await engine.judge([(t, p.claim) for p in question.points for t in texts])
        whole = coverage.plain(case["says"])
        for n, point in enumerate(question.points):
            p = max(values[n * len(texts) : (n + 1) * len(texts)])
            rows.append(
                (question.kind, p, coverage._finder(point.hear)(whole), n + 1 in case["covers"], case["q"], point.say)
            )

    def report(label: str, part: list, weight: float, limit: float, *, wrong: bool = False) -> float:
        import math

        guess = [math.log(max(p, 1e-4) / max(1 - p, 1e-4)) + weight * min(h, 2) >= limit for _, p, h, *_ in part]
        true = [r[3] for r in part]
        both = sum(g and t for g, t in zip(guess, true, strict=True))
        right = sum(g == t for g, t in zip(guess, true, strict=True)) / len(part)
        precision, recall = both / max(1, sum(guess)), both / max(1, sum(true))
        print(f"{label:22s} n={len(part):4d} agree {right:.3f}  precision {precision:.3f}  recall {recall:.3f}")
        if wrong:
            for g, r in zip(guess, part, strict=True):
                if g != r[3]:
                    print("   ", "too kind " if g else "too harsh", r[4], "|", r[5], f"p={r[1]:.2f} words={r[2]}")
        return right

    if "--tune" in sys.argv:
        for w in (0, 1, 1.5, 2, 2.5, 3, 4):
            for t in (-1, 0, 1, 2, 3, 4, 5):
                report(f"weight {w} limit {t}", rows, w, t)
        return
    for kind in ("topic", "story"):
        if part := [r for r in rows if r[0] == kind]:
            report(kind, part, coverage.WORDS_WEIGHT, coverage.LIMIT)
    report("all", rows, coverage.WORDS_WEIGHT, coverage.LIMIT, wrong=True)


asyncio.run(main())
