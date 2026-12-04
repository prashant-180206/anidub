from pathlib import Path

from anidub.config import load_config
from anidub.models import Line
from anidub.pipeline.subtitles import display_text, format_srt, srt_time

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_srt_time() -> None:
    assert srt_time(0) == "00:00:00,000"
    assert srt_time(61.25) == "00:01:01,250"


def test_format_srt_prefers_roman_hinglish() -> None:
    lines = [
        Line(
            id=1,
            start=1.2,
            end=2.5,
            speaker="SPEAKER_00",
            text_en="How are you?",
            text_hi_dev="तुम कैसे हो?",
            text_hi_roman="tum kaise ho?",
        )
    ]
    output = format_srt(lines, "roman_hinglish")
    assert "tum kaise ho?" in output
    assert "00:00:01,200 --> 00:00:02,500" in output


def test_display_text_defaults_to_devanagari() -> None:
    line = Line(
        id=1,
        start=0.0,
        end=1.0,
        speaker="SPEAKER_00",
        text_en="How are you?",
        text_hi_dev="तुम कैसे हो?",
        text_hi_roman="tum kaise ho?",
    )
    assert display_text(line) == "तुम कैसे हो?"
    assert "तुम कैसे हो?" in format_srt([line])


def test_write_subtitles(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(PROJECT_ROOT)
    from anidub.pipeline.subtitles import write_subtitles

    written = write_subtitles([], tmp_path, load_config("configs/default.yaml"))
    assert set(written) >= {"srt", "ass", "json"}
    assert all(path.exists() for path in written.values())
