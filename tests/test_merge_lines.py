from anidub.config import load_config
from anidub.models import Word
from anidub.pipeline.merge_lines import merge_words


def test_merge_words_splits_on_speaker_and_sentence() -> None:
    config = load_config("configs/default.yaml")
    words = [
        Word(0.0, 0.3, "Hello,", "SPEAKER_00"),
        Word(0.35, 0.7, "how", "SPEAKER_00"),
        Word(0.75, 1.0, "are", "SPEAKER_00"),
        Word(1.05, 1.3, "you?", "SPEAKER_00"),
        Word(1.5, 1.8, "I'm", "SPEAKER_01"),
        Word(1.85, 2.2, "fine.", "SPEAKER_01"),
    ]

    lines = merge_words(words, config)

    assert len(lines) == 2
    assert lines[0].text_en == "Hello, how are you?"
    assert lines[0].speaker == "SPEAKER_00"
    assert lines[1].text_en == "I'm fine."
    assert lines[1].speaker == "SPEAKER_01"
    assert lines[1].start == 1.5


def test_merge_words_splits_on_large_gap() -> None:
    words = [
        Word(0.0, 0.5, "First", "SPEAKER_00"),
        Word(2.0, 2.4, "second", "SPEAKER_00"),
    ]
    lines = merge_words(words, load_config("configs/default.yaml"))
    assert [line.text_en for line in lines] == ["First", "second"]
