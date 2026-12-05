from anidub.models import Line
from anidub.pipeline.tts import (
    line_audio_path,
    load_tts_cache,
    spoken_text,
)


def _line(**kwargs) -> Line:
    values = {
        "id": 1,
        "start": 0.0,
        "end": 1.0,
        "speaker": "SPEAKER_00",
        "text_en": "How are you?",
    }
    values.update(kwargs)
    return Line(**values)


def test_spoken_text_prefers_devanagari() -> None:
    line = _line(text_hi_dev="तुम कैसे हो?", text_hi_roman="tum kaise ho?")
    assert spoken_text(line) == "तुम कैसे हो?"


def test_spoken_text_prefers_translated_over_english() -> None:
    assert spoken_text(_line(text_hi_roman="tum kaise ho?")) == "tum kaise ho?"
    # Never dub the original English when translation is missing.
    assert spoken_text(_line()) == ""


def test_audio_filename_changes_with_text() -> None:
    first = line_audio_path(".", _line(voice_id="hf_alpha"), "नमस्ते", 1.0)
    second = line_audio_path(".", _line(voice_id="hf_alpha"), "अलविदा", 1.0)
    assert first.name != second.name


def test_load_tts_cache_rejects_audio_from_old_text(tmp_path) -> None:
    import json

    from anidub.config import load_config

    config = load_config("configs/default.yaml")
    line = _line(text_hi_dev="तुम कैसे हो?", text_hi_roman="tum kaise ho?")
    old = tmp_path / "line_0001.wav"
    old.touch()
    cache = tmp_path / "tts_result.json"
    cache.write_text(
        json.dumps(
            {
                "voice_map": {"SPEAKER_00": "Divya"},
                "paths": {"1": str(old)},
            }
        ),
        encoding="utf-8",
    )

    result = load_tts_cache(cache, [line], config)

    assert result.paths == {}


def test_load_tts_cache_accepts_matching_audio(tmp_path) -> None:
    import json

    from anidub.config import load_config

    config = load_config("configs/default.yaml")
    line = _line(text_hi_dev="तुम कैसे हो?")
    line.voice_id = "hf_alpha"
    fresh = line_audio_path(tmp_path, line, spoken_text(line), 1.0)
    fresh.touch()
    cache = tmp_path / "tts_result.json"
    cache.write_text(
        json.dumps(
            {
                "voice_map": {"SPEAKER_00": "hf_alpha"},
                "paths": {"1": str(fresh)},
            }
        ),
        encoding="utf-8",
    )

    result = load_tts_cache(cache, [line], config)

    assert result.paths == {1: fresh}


def test_build_description_uses_expressive_prompt() -> None:
    from anidub.config import load_config
    from anidub.pipeline.tts import _build_description

    config = load_config("configs/default.yaml")
    desc = _build_description("Divya", config)
    assert "Divya" in desc
    assert "expressive" in desc.lower()
    assert "very high quality" in desc.lower()
