"""Is somebody speaking, and have they finished?

Two small models answer that. Silero VAD says for every 32 ms whether there is a voice. When the voice
stops, Smart Turn listens to the last eight seconds and says whether that sounded like the end of a
thought or like somebody who is looking for the next word. The room waits longer in the second case:
nothing is worse in an interview than being interrupted while you think.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

RATE = 16_000
FRAME = 512  # 32 ms, what the voice detector was trained on
CONTEXT = 64
TURN_SECONDS = 8

Sound = np.ndarray[Any, np.dtype[np.float32]]


def _session(path: Path, threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class VoiceDetector:
    """One session for everybody; the state belongs to a `VoiceStream`."""

    def __init__(self, path: Path) -> None:
        self._session = _session(path, 1)

    def stream(self) -> "VoiceStream":
        return VoiceStream(self._session)


class VoiceStream:
    def __init__(self, session: Any) -> None:
        self._session = session
        self._state = np.zeros((2, 1, 128), np.float32)
        self._tail = np.zeros(CONTEXT, np.float32)

    def __call__(self, frame: Sound) -> float:
        """The probability that these 512 samples contain a voice."""
        sound = np.concatenate([self._tail, frame])
        out, self._state = self._session.run(
            None, {"input": sound[None], "state": self._state, "sr": np.array(RATE, np.int64)}
        )
        self._tail = frame[-CONTEXT:]
        return float(out[0, 0])


@lru_cache(maxsize=1)
def _mel_filters() -> np.ndarray[Any, Any]:
    """80 triangular filters on the Slaney mel scale, as Whisper uses them."""

    def to_mel(hz: Any) -> Any:
        hz = np.asarray(hz, float)
        return np.where(hz < 1000, hz * 3 / 200, 15 + np.log(np.maximum(hz, 1e-9) / 1000) * 27 / np.log(6.4))

    def to_hz(mel: Any) -> Any:
        return np.where(mel < 15, mel * 200 / 3, 1000 * np.exp(np.log(6.4) / 27 * (mel - 15)))

    bins = np.linspace(0, RATE / 2, 201)
    edges = to_hz(np.linspace(to_mel(0), to_mel(RATE / 2), 82))
    width = np.diff(edges)
    slopes = edges[:, None] - bins[None]
    filters = np.maximum(0, np.minimum(-slopes[:-2] / width[:-1, None], slopes[2:] / width[1:, None]))
    return np.asarray(filters * (2 / (edges[2:] - edges[:-2]))[:, None], np.float32)


def log_mel(sound: Sound) -> np.ndarray[Any, Any]:
    """Whisper's picture of a sound: 80 bands, one column for 10 ms."""
    padded = np.pad(sound, 200, mode="reflect")
    window = np.hanning(401)[:-1].astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:-1]
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    mel = np.log10(np.maximum(_mel_filters() @ power.T, 1e-10))
    mel = np.maximum(mel, mel.max() - 8)
    return np.asarray((mel + 4) / 4, np.float32)


class TurnDetector:
    def __init__(self, path: Path) -> None:
        self._session = _session(path, 2)

    def __call__(self, sound: Sound) -> float:
        """How likely it is that the speaker has finished, from the end of what was said."""
        size = TURN_SECONDS * RATE
        sound = sound[-size:]
        if len(sound) < size:
            sound = np.pad(sound, (size - len(sound), 0))
        sound = (sound - sound.mean()) / np.sqrt(sound.var() + 1e-7)
        out = self._session.run(None, {"input_features": log_mel(sound)[None]})
        return float(np.ravel(out[0])[0])
