from types import SimpleNamespace

from anidub.pipeline.asr import transcript_from_dict, words_from_segments


def test_words_from_segments() -> None:
    segments = [
        SimpleNamespace(
            text=" Hello world.",
            words=[
                SimpleNamespace(word=" Hello", start=0.0, end=0.3, probability=0.9),
                SimpleNamespace(word=" world.", start=0.35, end=0.7, probability=0.8),
            ],
        )
    ]

    text, words = words_from_segments(segments)

    assert text == "Hello world."
    assert [word.text for word in words] == ["Hello", "world."]
    assert words[0].start == 0.0
    assert words[1].end == 0.7
    assert words[1].confidence == 0.8


def test_words_from_segments_handles_missing_probability() -> None:
    segments = [
        SimpleNamespace(
            text="ok",
            words=[SimpleNamespace(word="ok", start=1.0, end=1.2, probability=None)],
        )
    ]
    _, words = words_from_segments(segments)
    assert words[0].confidence == 1.0


def test_transcript_from_dict() -> None:
    transcript = transcript_from_dict(
        {
            "text": "hi",
            "words": [{"start": 0, "end": 1, "text": "hi", "speaker": "SPEAKER_00"}],
            "language": "en",
            "model": "small.en",
            "duration": 1.0,
            "warnings": [],
        }
    )
    assert transcript.text == "hi"
    assert transcript.words[0].speaker == "SPEAKER_00"
    assert transcript.model == "small.en"
