from anidub.config import load_config
from anidub.models import Word
from anidub.pipeline.diarize import assign_words_to_turns, manual_turns


def test_assign_words_by_overlap() -> None:
    turns = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
        {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01"},
    ]
    words = [Word(0.2, 0.5, "hello"), Word(1.2, 1.6, "there")]

    assigned = assign_words_to_turns(words, turns)

    assert [word.speaker for word in assigned] == ["SPEAKER_00", "SPEAKER_01"]
    assert [word.text for word in assigned] == ["hello", "there"]


def test_assign_word_to_nearest_turn_without_overlap() -> None:
    turns = [{"start": 5.0, "end": 6.0, "speaker": "SPEAKER_02"}]
    assigned = assign_words_to_turns([Word(0.0, 0.2, "x")], turns)
    assert assigned[0].speaker == "SPEAKER_02"


def test_no_turns_keeps_existing_speaker() -> None:
    word = Word(0.0, 1.0, "x", "SPEAKER_09")
    assert assign_words_to_turns([word], [])[0].speaker == "SPEAKER_09"


def test_manual_turns_from_config() -> None:
    config = load_config("configs/default.yaml")
    assert manual_turns(config) == []

    config["diarization"]["manual_turns"] = [
        {"start": 0, "end": 2, "speaker": "SPEAKER_00"}
    ]
    turns = manual_turns(config)
    assert turns[0]["speaker"] == "SPEAKER_00"
    assert turns[0]["start"] == 0.0
