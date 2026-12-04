from anidub.config import load_config
from anidub.models import Line
from anidub.pipeline.translate import (
    apply_glossary,
    code_mix,
    normalise_itrans,
    translate_lines,
)


def test_normalise_itrans() -> None:
    assert normalise_itrans("tum aa gaye~n") == "tum a gayen"
    assert normalise_itrans("kya kar rahe ho?") == "kya kar rahe ho?"


def test_apply_glossary() -> None:
    assert apply_glossary("Naruto and Sasuke", {"Naruto": "naruto"}) == (
        "naruto and Sasuke"
    )


def test_code_mix_uses_config_replacements() -> None:
    config = load_config("configs/default.yaml")
    assert code_mix("hello friend", config) == "hello yaar"


def test_translate_lines_with_backend_none_keeps_devanagari_only() -> None:
    config = load_config("configs/default.yaml")
    config["translation"]["backend"] = "none"
    line = Line(
        id=1,
        start=0.0,
        end=1.0,
        speaker="SPEAKER_00",
        text_en="hey friend",
        text_hi_roman="stale roman text",
    )

    result = translate_lines([line], config)

    assert result.backend == "none"
    assert line.text_hi_dev is None
    assert line.text_hi_roman is None
    assert line.meta["translation_fallback"] == "english"
    assert result.warnings


def test_roman_transliteration_is_opt_in() -> None:
    config = load_config("configs/default.yaml")
    config["translation"]["backend"] = "none"
    config["output"]["write_roman"] = True
    line = Line(id=1, start=0.0, end=1.0, speaker="SPEAKER_00", text_en="hey friend")

    translate_lines([line], config)

    assert line.text_hi_dev is None
    assert line.text_hi_roman == "hey yaar"
