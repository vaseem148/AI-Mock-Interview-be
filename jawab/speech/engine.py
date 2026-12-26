"""Hearing, speaking and judging, on the processor of this server.

* The recogniser (parakeet-tdt-0.6b-redux) writes down what was said, "um" and repeated starts included.
  Most models clean those away, and then there is nothing left to give feedback on.
* The voice (Supertonic 3) speaks the questions, with ten different people.
* The judge (deberta-v3-xsmall, trained on natural language inference) reads a stretch of an answer
  and a claim, and says whether the one follows from the other.
* The ears (Silero VAD, Smart Turn) are in `turns.py`.

No sound leaves the machine. The files are downloaded once (about 620 MB), from fixed versions, and
checked against their SHA-256.
"""

import asyncio
import hashlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
import numpy as np
import structlog

from jawab.speech.sound import resample
from jawab.speech.turns import RATE, Sound, TurnDetector, VoiceDetector

log = structlog.get_logger("models")

VOICE_RATE = 24_000

_HF = "https://huggingface.co"
_RECOGNISER = (
    f"{_HF}/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int4/resolve/1c67bb26a4625f3167c2e6fc16394cba227151a3"
)
_VOICE = (
    f"{_HF}/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4"
)
_JUDGE = f"{_HF}/MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33/resolve/262ae02f29173eec1c250f90804dc7edc677dcff"
_TURN = f"{_HF}/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
_SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

# where it goes, where it comes from, SHA-256
FILES: list[tuple[str, str, str]] = [
    ("recogniser/encoder.int4.weights", f"{_RECOGNISER}/encoder.int4.weights", "5fbbdc7f17fc2ef4895210425a656472b9015afd66183a3dab6822219def1a91"),
    ("recogniser/encoder.int4.onnx", f"{_RECOGNISER}/encoder.int4.onnx", "cb828d8fafdaa1cc6d1778bc3f2749bd537a84c4203f461abe703f5cc246f0ee"),
    ("recogniser/decoder.int8.onnx", f"{_RECOGNISER}/decoder.int8.onnx", "208eb17e9580245ee596a467045e5bd013e4a4225df30f53b801743406223453"),
    ("recogniser/joiner.int8.onnx", f"{_RECOGNISER}/joiner.int8.onnx", "b37a7e10c1747684caba81f4209068a9dc8427f80ba4a180b9d9b05d045d2e40"),
    ("recogniser/tokens.txt", f"{_RECOGNISER}/tokens.txt", "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
    ("voice/vector_estimator.int8.onnx", f"{_VOICE}/vector_estimator.int8.onnx", "20cd86fa5c6effedfda0e7cffe5b0569ca401c440a0c3a1d72bf39286c0db3fd"),
    ("voice/text_encoder.int8.onnx", f"{_VOICE}/text_encoder.int8.onnx", "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff"),
    ("voice/vocoder.int8.onnx", f"{_VOICE}/vocoder.int8.onnx", "e923d60f53f95eb1ce235f1dc33ec56d9c057823c96fa6f8acf98f32b0da6152"),
    ("voice/duration_predictor.int8.onnx", f"{_VOICE}/duration_predictor.int8.onnx", "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db"),
    ("voice/voice.bin", f"{_VOICE}/voice.bin", "67d5209b0ee8ce6c74105ffbe12fe6a7628aea3b4ba2fcb308a4a67938a93ce8"),
    ("voice/unicode_indexer.bin", f"{_VOICE}/unicode_indexer.bin", "8402ca48e5189a8950138580b0fff64db6f072f24ac07cd54ba8b2fbb9883b30"),
    ("voice/tts.json", f"{_VOICE}/tts.json", "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09"),
    ("judge/model.onnx", f"{_JUDGE}/onnx/model_quantized.onnx", "1fbf78872ceab4e8003eaa0696896008c019d5a239be734c5d6230f312ad480e"),
    ("judge/tokenizer.json", f"{_JUDGE}/tokenizer.json", "05402ffae6dd382a8491b1d29bfc139bec5d332662e86a026f433ce54c25c202"),
    ("ears/turn.onnx", f"{_TURN}/smart-turn-v3.2-cpu.onnx", "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"),
    ("ears/vad.onnx", f"{_SHERPA}/silero_vad_v5.onnx", "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396"),
]  # fmt: skip


@dataclass
class Word:
    text: str
    start: float
    end: float

    def later(self, seconds: float) -> "Word":
        return Word(self.text, self.start + seconds, self.end + seconds)


class Engine(Protocol):
    """What the room needs. The tests use a stand-in that hears what they tell it to."""

    @property
    def ready(self) -> bool: ...
    async def prepare(self) -> None: ...
    def listen(self) -> Callable[[Sound], float]: ...
    async def words(self, sound: Sound) -> list[Word]: ...
    async def finished(self, sound: Sound) -> float: ...
    async def speak(self, text: str, voice: int, speed: float = 1.0) -> Sound: ...
    async def judge(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


State = Literal["missing", "downloading", "loading", "ready", "failed"]


class LocalEngine:
    def __init__(self, folder: str | Path, threads: int = 4) -> None:
        self.folder = Path(folder)
        self.threads = threads
        self.state: State = "missing"
        self.progress = 0.0
        self.error = ""
        # Hearing and speaking have threads of their own, so a report that is being written never holds
        # up a conversation.
        self._hear = ThreadPoolExecutor(2, thread_name_prefix="hear")
        self._speak = ThreadPoolExecutor(1, thread_name_prefix="speak")
        self._judge = ThreadPoolExecutor(4, thread_name_prefix="judge")

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def missing(self) -> list[tuple[str, str, str]]:
        return [f for f in FILES if not (self.folder / f[0]).exists()]

    async def prepare(self) -> None:
        """Download what is missing and load the models. Runs in the background after the start."""
        try:
            if wanted := self.missing():
                self.state = "downloading"
                log.info("models_download", files=len(wanted))
                await self._download(wanted)
            self.state = "loading"
            await asyncio.get_running_loop().run_in_executor(self._hear, self._load)
            self.state, self.progress = "ready", 1.0
            log.info("models_ready")
        except (httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
            self.state, self.error = "failed", f"{type(exc).__name__}: {exc}"[:300]
            log.error("models_failed", error=self.error)

    async def _download(self, files: list[tuple[str, str, str]]) -> None:
        async with httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(30, read=60)) as client:
            for n, (name, url, sha256) in enumerate(files):
                target = self.folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                for attempt in range(3):
                    digest = hashlib.sha256()
                    try:
                        async with client.stream("GET", url, headers={"User-Agent": "model-download"}) as response:
                            response.raise_for_status()
                            with part.open("wb") as out:
                                async for chunk in response.aiter_bytes(1 << 20):
                                    out.write(chunk)
                                    digest.update(chunk)
                        if digest.hexdigest() != sha256:
                            raise ValueError(f"{name} does not have the expected content")
                        break
                    except (httpx.HTTPError, ValueError):
                        if attempt == 2:
                            raise
                        await asyncio.sleep(2 * (attempt + 1))
                part.replace(target)
                self.progress = (n + 1) / len(files)

    def _load(self) -> None:
        import onnxruntime as ort
        import sherpa_onnx
        from tokenizers import Tokenizer

        def path(name: str) -> str:
            return str(self.folder / name)

        self._recogniser = sherpa_onnx.OfflineRecognizer.from_transducer(
            tokens=path("recogniser/tokens.txt"), encoder=path("recogniser/encoder.int4.onnx"),
            decoder=path("recogniser/decoder.int8.onnx"), joiner=path("recogniser/joiner.int8.onnx"),
            num_threads=self.threads, model_type="nemo_transducer", feature_dim=128,
        )  # fmt: skip
        supertonic = sherpa_onnx.OfflineTtsSupertonicModelConfig(
            duration_predictor=path("voice/duration_predictor.int8.onnx"),
            text_encoder=path("voice/text_encoder.int8.onnx"),
            vector_estimator=path("voice/vector_estimator.int8.onnx"),
            vocoder=path("voice/vocoder.int8.onnx"),
            tts_json=path("voice/tts.json"),
            unicode_indexer=path("voice/unicode_indexer.bin"),
            voice_style=path("voice/voice.bin"),
        )
        model = sherpa_onnx.OfflineTtsModelConfig(supertonic=supertonic, num_threads=self.threads, provider="cpu")
        self._tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model))

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # pairs run next to each other instead
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        self._nli = ort.InferenceSession(path("judge/model.onnx"), options, providers=["CPUExecutionProvider"])
        self._nli_inputs = {i.name for i in self._nli.get_inputs()}
        self._tokenizer = Tokenizer.from_file(path("judge/tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(384, strategy="only_first")
        self._voice = VoiceDetector(self.folder / "ears/vad.onnx")
        self._turn = TurnDetector(self.folder / "ears/turn.onnx")

    async def _run[T](self, pool: ThreadPoolExecutor, work: Callable[[], T]) -> T:
        if not self.ready:
            raise RuntimeError("The models are not loaded yet")
        return await asyncio.get_running_loop().run_in_executor(pool, work)

    def listen(self) -> Callable[[Sound], float]:
        return self._voice.stream()

    async def finished(self, sound: Sound) -> float:
        return await self._run(self._hear, partial(self._turn, sound))

    async def words(self, sound: Sound) -> list[Word]:
        return await self._run(self._hear, partial(self._words, sound))

    def _words(self, sound: Sound) -> list[Word]:
        stream = self._recogniser.create_stream()
        stream.accept_waveform(RATE, sound)
        self._recogniser.decode_stream(stream)
        found: list[Word] = []
        result = stream.result
        for token, start, length in zip(result.tokens, result.timestamps, result.durations, strict=False):
            if token.startswith(" ") or not found:
                found.append(Word(token.strip(), float(start), float(start + length)))
            else:
                found[-1].text += token
                found[-1].end = float(start + length)
        return [w for w in found if w.text]

    async def speak(self, text: str, voice: int, speed: float = 1.0) -> Sound:
        return await self._run(self._speak, partial(self._say, text, voice, speed))

    def _say(self, text: str, voice: int, speed: float) -> Sound:
        import sherpa_onnx

        config = sherpa_onnx.GenerationConfig()
        config.sid, config.speed, config.num_steps = voice, speed, 5
        config.extra = {"lang": "en"}
        audio = self._tts.generate(text, config)
        return resample(np.asarray(audio.samples, np.float32), audio.sample_rate, VOICE_RATE)

    async def judge(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return await asyncio.gather(*(self._run(self._judge, partial(self._follows, *pair)) for pair in pairs))

    def _follows(self, text: str, claim: str) -> float:
        e = self._tokenizer.encode(text, claim)
        feed: dict[str, Any] = {
            "input_ids": np.array([e.ids], np.int64),
            "attention_mask": np.array([e.attention_mask], np.int64),
            "token_type_ids": np.array([e.type_ids], np.int64),
        }
        yes, no = self._nli.run(None, {k: v for k, v in feed.items() if k in self._nli_inputs})[0][0]
        return float(1 / (1 + np.exp(float(no) - float(yes))))

    def close(self) -> None:
        for pool in (self._hear, self._speak, self._judge):
            pool.shutdown(wait=False, cancel_futures=True)
