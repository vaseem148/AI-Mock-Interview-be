import io
import zipfile

import numpy as np
import pytest

from jawab import papers
from jawab.core.errors import AppError
from jawab.speech.engine import Word
from jawab.speech.measures import measure
from jawab.speech.sound import from_pcm, mouth, resample, to_mp3, to_pcm


def tone(hertz: float, seconds: float, loud: float = 0.2, rate: int = 16_000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (loud * sum(np.sin(2 * np.pi * hertz * k * t) / k for k in (1, 2, 3))).astype(np.float32)


def test_the_resampler_keeps_what_fits_and_removes_what_does_not() -> None:
    low = resample(tone(440, 1, rate=48_000), 48_000, 16_000)
    assert abs(len(low) - 16_000) <= 2
    t = np.arange(48_000) / 48_000
    high = resample(np.sin(2 * np.pi * 11_000 * t).astype(np.float32), 48_000, 16_000)
    assert np.abs(high[200:-200]).max() < 0.01, "11 kHz would come back as a tone of 5 kHz"


def test_pcm_there_and_back() -> None:
    sound = tone(200, 0.1)
    assert np.abs(from_pcm(to_pcm(sound)) - sound).max() < 1e-4
    assert to_mp3(sound)[:2] in (b"\xff\xfb", b"\xff\xf3", b"ID")


def test_pitch_loudness_and_pauses_are_found() -> None:
    sound = np.concatenate([np.zeros(8000), tone(120, 1), np.zeros(16_000), tone(120, 1, loud=0.05)]).astype(np.float32)
    words = [Word("one", 0.5, 1.5), Word("two.", 2.5, 3.5)]
    m, typed = measure(sound, words)
    assert m.pitch == pytest.approx(120, abs=3)
    assert m.delay == pytest.approx(0.5, abs=0.05)
    assert m.pauses[0][1] == pytest.approx(1.0, abs=0.1)
    assert typed[0]["v"] - typed[1]["v"] == pytest.approx(12, abs=1.5)
    assert len(m.line) == pytest.approx(35, abs=2)


def test_a_mouth_is_shut_in_silence_and_open_in_speech() -> None:
    shapes = mouth(np.concatenate([np.zeros(24_000), tone(200, 1, rate=24_000)]).astype(np.float32))
    assert len(shapes) == 50
    assert max(shapes[:24]) == 0
    assert np.mean([s % 10 for s in shapes[26:]]) > 3


def docx(text: str) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>',
        )
    return out.getvalue()


def test_a_cv_in_word_is_read() -> None:
    text = "Led a team of four people and moved the shop to PostgreSQL. " * 3
    assert "PostgreSQL" in papers.read("cv.docx", docx(text))


@pytest.mark.parametrize(
    ("name", "data"), [("cv.exe", b"MZ\x01\x02" * 100), ("cv.pdf", b"%PDF-1.7 broken"), ("cv.docx", b"PK broken")]
)
def test_a_file_that_is_no_cv_is_refused(name: str, data: bytes) -> None:
    with pytest.raises(AppError):
        papers.read(name, data)


def test_a_document_cannot_read_files_of_the_server() -> None:
    evil = io.BytesIO()
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr(
            "word/document.xml",
            '<!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/passwd">]><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>&x; hello</w:t></w:r></w:p></w:body></w:document>',
        )
    try:
        text = papers.read("cv.docx", evil.getvalue())
    except AppError:
        return
    assert "root:" not in text


def test_questions_point_at_the_line_they_come_from() -> None:
    cv = "Backend developer, 2021 to 2025\n- Improved the performance of the search\n- Led a team of three developers"
    found = papers.questions(cv, "We are looking for somebody with Kubernetes and Python.", 6)
    assert found
    assert all(q.source and len(q.points) >= 3 for q in found)
