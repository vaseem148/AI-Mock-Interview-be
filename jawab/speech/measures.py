"""How something was said: pace, loudness, pitch and pauses, for the whole answer and for each word."""

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from jawab.speech.engine import Word
from jawab.speech.turns import RATE, Sound

HOP = RATE // 50  # one value for 20 ms
LINE_RATE = 10  # points of the drawn line for one second
PAUSE = 0.35
SILENT = -999
FILLERS = {"um", "uh", "uhm", "umm", "uhh", "erm", "er", "hmm", "mm", "mhm", "ah"}


def bare(word: str) -> str:
    return word.lower().strip(".,?!;:\"'()-…")


def is_filler(word: str) -> bool:
    return bare(word) in FILLERS


@dataclass
class Voice:
    """Loudness in decibels and pitch in hertz (0 where nothing is sung), 50 times a second."""

    loud: np.ndarray[Any, Any]
    pitch: np.ndarray[Any, Any]


def listen(sound: Sound) -> Voice:
    n = len(sound) // HOP
    if n < 4:
        return Voice(np.full(n, -80.0), np.zeros(n))
    frames = sound[: n * HOP].reshape(n, HOP)
    loud = 20 * np.log10(np.sqrt((frames**2).mean(1)) + 1e-4)
    return Voice(loud, _pitch(sound, n, loud))


def _pitch(sound: Sound, n: int, loud: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Autocorrelation over 40 ms: the shift at which the voice looks most like itself."""
    size, low, high = 640, RATE // 400, RATE // 70
    padded = np.pad(sound, (size // 2, size))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::HOP][:n]
    window = np.hanning(size)
    shape = np.fft.irfft(np.abs(np.fft.rfft(window, 2048)) ** 2)[: high + 1]
    floor = np.percentile(loud, 90) - 30
    out = np.zeros(n)
    for a in range(0, n, 500):  # ten seconds at a time keep the memory small
        part = frames[a : a + 500]
        part = (part - part.mean(1, keepdims=True)) * window
        same = np.fft.irfft(np.abs(np.fft.rfft(part, 2048, axis=1)) ** 2, axis=1)[:, : high + 1]
        same = same / (same[:, :1] + 1e-9) / (shape / shape[0])
        rows = np.arange(len(same))
        shift = low + same[:, low : high + 1].argmax(1)
        sure = same[rows, shift]
        # Twice the period fits nearly as well. Take the shorter one when it is almost as good.
        half = shift // 2
        shift = np.where((half >= low) & (same[rows, half] > 0.88 * sure), half, shift)
        out[a : a + 500] = np.where((sure > 0.45) & (loud[a : a + 500] > floor), RATE / shift, 0)
    voiced = out > 0
    if voiced.sum() > 10:
        middle = np.median(out[voiced])
        out[(out > middle * 1.9) | (out < middle * 0.53)] = 0
    return out


@dataclass
class Measures:
    seconds: float = 0.0  # from the first to the last word
    delay: float = 0.0  # silence before the first word
    words: int = 0
    pace: int = 0  # words a minute while speaking, pauses taken out
    fillers: int = 0
    pauses: list[list[float]] = field(default_factory=list)  # start and length of every pause
    loud: float = 0.0
    pitch: int = 0
    lively: float = 0.0  # how far the pitch moves, in semitones
    line: list[list[int]] = field(default_factory=list)  # loudness 0-100, pitch in tenths of a semitone


def measure(sound: Sound, words: list[Word]) -> tuple[Measures, list[dict[str, Any]]]:
    """The measures of an answer, and its words with the numbers that set their type."""
    if not words:
        return Measures(), []
    voice = listen(sound)
    m = Measures(words=sum(not is_filler(w.text) for w in words), fillers=sum(is_filler(w.text) for w in words))
    m.delay = round(words[0].start, 2)
    m.seconds = round(words[-1].end - words[0].start, 2)
    gaps = [(a.end, b.start - a.end) for a, b in itertools.pairwise(words)]
    m.pauses = [[round(at, 2), round(length, 2)] for at, length in gaps if length >= PAUSE]
    talking = max(0.5, m.seconds - sum(length for _, length in m.pauses))
    m.pace = round(m.words / talking * 60) if m.words >= 5 else 0

    def level(word: Word) -> float:
        a = min(int(word.start * 50), max(0, len(voice.loud) - 1))
        part = voice.loud[a : max(a + 1, int(word.end * 50) + 1)]
        return float(np.percentile(part, 90)) if len(part) else -80.0

    levels = [level(w) for w in words]
    usual = float(np.median(levels))
    m.loud = round(usual, 1)
    # Long words take longer, so a word is slow or fast compared with others of its length.
    took = [max(0.06, w.end - w.start) / (0.12 + 0.055 * len(bare(w.text))) for w in words]
    own = float(np.median(took))
    typed = [
        {
            "t": w.text,
            "s": round(w.start, 2),
            "e": round(w.end, 2),
            "v": round(float(np.clip(loud - usual, -14, 10)), 1),
            "w": round(float(np.clip(t / own, 0.4, 2.5)), 2),
            **({"f": 1} if is_filler(w.text) else {}),
        }
        for w, loud, t in zip(words, levels, took, strict=True)
    ]
    sung = voice.pitch[voice.pitch > 0]
    if len(sung) > 20:
        middle = float(np.median(sung))
        m.pitch = round(middle)
        steps = 12 * np.log2(sung / middle)
        m.lively = round(float(np.percentile(steps, 90) - np.percentile(steps, 10)), 1)
    m.line = _line(voice, m.pitch, usual)
    return m, typed


def _line(voice: Voice, middle: int, usual: float) -> list[list[int]]:
    step = 50 // LINE_RATE
    out = []
    for a in range(0, len(voice.loud) - step + 1, step):
        loud = float(voice.loud[a : a + step].max())
        sung = voice.pitch[a : a + step]
        sung = sung[sung > 0]
        level = int(np.clip((loud - usual + 30) / 40 * 100, 0, 100))
        tone = round(120 * float(np.log2(np.median(sung) / middle))) if len(sung) >= 2 and middle else SILENT
        out.append([level, tone])
    return out
