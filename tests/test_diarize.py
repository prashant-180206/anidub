import numpy as np
import pytest

from anidub.config import load_config
from anidub.models import Word
from anidub.pipeline.diarize import (
    _collect_turns,
    _line_groups,
    _map_clusters_to_speakers,
    _refine_turns_with_embeddings,
    assign_words_to_turns,
    diarization_from_dict,
    manual_turns,
    smooth_turns,
)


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


def test_smooth_turns_removes_flicker_and_merges() -> None:
    turns = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
        {"start": 1.0, "end": 1.05, "speaker": "SPEAKER_01"},
        {"start": 1.05, "end": 2.0, "speaker": "SPEAKER_00"},
        {"start": 2.1, "end": 2.5, "speaker": "SPEAKER_01"},
        {"start": 2.6, "end": 3.0, "speaker": "SPEAKER_01"},
    ]

    smoothed = smooth_turns(turns, min_turn_s=0.12, merge_gap_s=0.2)

    assert smoothed == [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
        {"start": 2.1, "end": 3.0, "speaker": "SPEAKER_01"},
    ]


def test_assign_word_uses_midpoint_for_exclusive_turns() -> None:
    turns = [
        {"start": 0.0, "end": 0.49, "speaker": "SPEAKER_00"},
        {"start": 0.49, "end": 0.8, "speaker": "SPEAKER_01"},
    ]
    # The midpoint (0.5) belongs to SPEAKER_01 even though the raw overlap with
    # SPEAKER_00 is larger. Exclusive diarization makes the midpoint reliable.
    assigned = assign_words_to_turns([Word(0.0, 1.0, "crossing")], turns)
    assert assigned[0].speaker == "SPEAKER_01"


class _Segment:
    def __init__(self, start: float, end: float) -> None:
        self.start = start
        self.end = end


class _Output:
    def __init__(self) -> None:
        self.speaker_diarization = [
            (_Segment(0.0, 2.0), "SPEAKER_00"),
            (_Segment(2.0, 3.0), "SPEAKER_01"),
        ]
        self.exclusive_speaker_diarization = [
            (_Segment(0.0, 1.0), "SPEAKER_00"),
            (_Segment(1.0, 3.0), "SPEAKER_01"),
        ]


def test_collect_turns_prefers_exclusive_diarization() -> None:
    turns, exclusive = _collect_turns(_Output(), exclusive=True)
    assert exclusive is True
    assert len(turns) == 2
    assert turns[1]["speaker"] == "SPEAKER_01"
    assert turns[1]["start"] == 1.0


def test_stale_diarization_cache_is_rejected() -> None:
    with pytest.raises(ValueError, match="stale diarization cache"):
        diarization_from_dict({"turns": []}, [])


def test_line_groups_split_on_subtitle_boundaries() -> None:
    config = load_config("configs/default.yaml")
    words = [
        Word(0.0, 0.4, "one"),
        Word(0.5, 0.9, "two"),
        Word(2.0, 2.4, "three"),
    ]
    groups = _line_groups(words, config)
    assert [[word.text for word in group] for group in groups] == [
        ["one", "two"],
        ["three"],
    ]


def test_map_clusters_keeps_unique_speaker_labels() -> None:
    turns = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
        {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01"},
    ]
    groups = [
        [Word(0.1, 0.4, "a")],
        [Word(1.1, 1.4, "b")],
    ]
    mapping = _map_clusters_to_speakers(
        [0, 1], groups, turns, ["SPEAKER_00", "SPEAKER_01"]
    )
    assert mapping == {0: "SPEAKER_00", 1: "SPEAKER_01"}


def test_refine_turns_uses_utterance_embeddings(monkeypatch) -> None:
    from anidub.pipeline import diarize

    config = load_config("configs/default.yaml")
    words = [
        Word(0.0, 0.4, "a"),
        Word(2.0, 2.4, "b"),
        Word(4.0, 4.4, "c"),
        Word(6.0, 6.4, "d"),
    ]
    turns = [
        {"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00"},
        {"start": 4.0, "end": 6.5, "speaker": "SPEAKER_01"},
    ]
    monkeypatch.setattr(
        diarize,
        "_embed_utterances",
        lambda *args, **kwargs: np.array(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        ),
    )

    class _Pipeline:
        _embedding = object()

    refined, warnings = _refine_turns_with_embeddings(
        turns, words, "unused.wav", config, _Pipeline()
    )

    assert [turn["speaker"] for turn in refined] == [
        "SPEAKER_00",
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_01",
    ]
    assert refined[0]["start"] == 0.0
    assert refined[2]["start"] == 4.0
    assert any("refined" in warning for warning in warnings)
