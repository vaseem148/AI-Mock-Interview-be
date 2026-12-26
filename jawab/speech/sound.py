"""Small tools for sound: changing the rate, storing it, and what the mouth of the interviewer does."""

import io
from math import gcd
from typing import Any

import numpy as np

Sound = np.ndarray[Any, np.dtype[np.float32]]

MOUTH_RATE = 25  # mouth positions for one second of speech


def resample(sound: Sound, source: int, target: int) -> Sound:
    """A Hann-windowed sinc filter, evaluated only where an output sample is needed."""
    if source == target or not len(sound):
        return sound
    g = gcd(source, target)
    up, down = target // g, source // g
    half = 16 * max(up, down)
    t = np.arange(-half, half + 1)
    cut = 0.92 / max(up, down)
    taps = (np.sinc(t * cut) * cut * up * np.hanning(len(t))).astype(np.float32)
    at = np.arange(int(np.ceil(len(sound) * up / down))) * down
    first = -((half - at) // up)  # the first input sample under the filter
    width = 2 * half // up + 1
    padded = np.pad(sound, width)
    out = np.zeros(len(at), np.float32)
    for k in range(width):
        n = first + k
        tap = at - n * up + half
        inside = (tap >= 0) & (tap <= 2 * half)
        source_at = np.clip(n + width, 0, len(padded) - 1)
        out += np.where(inside, padded[source_at] * taps[np.clip(tap, 0, 2 * half)], 0).astype(np.float32)
    return out


def to_pcm(sound: Sound) -> bytes:
    return bytes((np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes())


def from_pcm(data: bytes) -> Sound:
    return np.asarray(np.frombuffer(data[: len(data) // 2 * 2], "<i2") / 32768, np.float32)


def to_mp3(sound: Sound, rate: int = 16_000) -> bytes:
    import soundfile

    out = io.BytesIO()
    soundfile.write(
        out, sound, rate, format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="CONSTANT", compression_level=0.8
    )
    return out.getvalue()


def mouth(sound: Sound, rate: int = 24_000) -> list[int]:
    """How far the mouth is open (0 to 9), plus 10 when the lips are round, 25 times a second.

    Loud means open. "oo" and "oh" have their energy low, "ee" and "s" have it high.
    """
    size = rate // MOUTH_RATE
    if len(sound) < size:
        return []
    frames = sound[: len(sound) // size * size].reshape(-1, size)
    loud = np.sqrt((frames**2).mean(1))
    top = float(np.percentile(loud, 95)) or 1.0
    opened = np.where(loud < 0.06 * top, 0, np.clip((loud / top) ** 0.7 * 9, 0, 9))
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) ** 2
    centre = (spectrum * np.fft.rfftfreq(size, 1 / rate)).sum(1) / (spectrum.sum(1) + 1e-9)
    return [int(o) + (10 if c < 520 and o >= 2 else 0) for o, c in zip(opened, centre, strict=True)]
