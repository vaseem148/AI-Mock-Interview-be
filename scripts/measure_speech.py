"""How well does the recogniser hear real people, "um" included?

    uv run --with jiwer --with whisper-normalizer python scripts/measure_speech.py

60 utterances of at least seven seconds from recorded meetings (AMI corpus, CC BY 4.0, validation part,
headset microphones). The model was chosen with recordings from the test part, so these are new to it.
"""

import io
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import jiwer
import soundfile
from whisper_normalizer.english import EnglishTextNormalizer

from jawab.core.config import ROOT
from jawab.speech.engine import LocalEngine
from jawab.speech.sound import resample
from jawab.speech.turns import RATE

ROWS = "https://datasets-server.huggingface.co/rows"
SAMPLE = ROOT / ".cache" / "ami"
FILLER = re.compile(r"\b(um+|uh+|uhm+|erm|er)\b", re.IGNORECASE)


def fetch(count: int = 60) -> None:
    SAMPLE.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=40, follow_redirects=True) as web:

        def rows(offset: int, length: int) -> dict:
            for wait in (1, 3, 8, 15):
                answer = web.get(
                    ROWS,
                    params={
                        "dataset": "edinburghcstr/ami", "config": "ihm", "split": "validation",
                        "offset": offset, "length": length,
                    },
                )  # fmt: skip
                if answer.status_code == 200:
                    return answer.json()
                time.sleep(wait)
            answer.raise_for_status()
            return {}

        def keep(name: str, address: str) -> None:
            if not (SAMPLE / name).exists():
                sound, rate = soundfile.read(io.BytesIO(web.get(address).raise_for_status().content), dtype="float32")
                soundfile.write(SAMPLE / name, sound if sound.ndim == 1 else sound.mean(1), rate)

        total = rows(0, 1)["num_rows_total"]
        chance = random.Random(11)
        texts: dict[str, str] = {}
        with ThreadPoolExecutor(8) as several:
            work = []
            for offset in chance.sample(range(0, total - 100, 100), 40):
                for row in (r["row"] for r in rows(offset, 100)["rows"]):
                    if 7 <= row["end_time"] - row["begin_time"] <= 25 and len(texts) < count:
                        name = f"{len(texts):02}.wav"
                        texts[name] = row["text"]
                        work.append(several.submit(keep, name, row["audio"][0]["src"]))
                if len(texts) >= count:
                    break
            for one in work:
                one.result()
    (SAMPLE / "texts.json").write_text(json.dumps(texts, indent=1), encoding="utf-8")


def main() -> None:
    if not (SAMPLE / "texts.json").exists():
        fetch()
    texts: dict[str, str] = json.loads((SAMPLE / "texts.json").read_text(encoding="utf-8"))
    engine = LocalEngine(ROOT / ".cache" / "models")
    engine._load()
    plain = EnglishTextNormalizer()
    sounds = {}
    for name in texts:
        sound, rate = soundfile.read(SAMPLE / name, dtype="float32")
        sounds[name] = sound if rate == RATE else resample(sound, rate, RATE)
    engine._words(sounds[next(iter(sounds))])  # the first run is slower

    began = time.perf_counter()
    heard = {name: " ".join(w.text for w in engine._words(sound)) for name, sound in sounds.items()}
    took = time.perf_counter() - began
    seconds = sum(len(s) for s in sounds.values()) / RATE

    pairs = [(plain(texts[n]), plain(heard[n])) for n in texts if plain(texts[n])]
    found = extra = there = 0
    for name, text in texts.items():
        a, b = len(FILLER.findall(text)), len(FILLER.findall(heard[name]))
        there, found, extra = there + a, found + min(a, b), extra + max(0, b - a)
    print(f"{len(texts)} utterances, {seconds:.0f} seconds, {seconds / took:.1f} times faster than real time")
    print(f"word error rate {jiwer.wer([a for a, _ in pairs], [b for _, b in pairs]):.1%} (without um and uh)")
    print(f"um and uh: {found} of {there} written down, {extra} more that nobody said")


if __name__ == "__main__":
    main()
