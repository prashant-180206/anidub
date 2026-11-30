"""Speaker diarization stage.

Phase 1: ``pyannote/speaker-diarization-community-1`` on CPU, with a manual
turn map fallback when the Hugging Face token or model is unavailable.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anidub.config import get
from anidub.models import Word
from anidub.utils.cache import read_json
from anidub.utils.download import model_download


@dataclass(slots=True)
class DiarizationResult:
    turns: list[dict[str, Any]]
    words: list[Word]
    speakers: list[str]
    backend: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "speakers": self.speakers,
            "turns": self.turns,
            "warnings": self.warnings,
        }


def diarization_from_dict(data: dict[str, Any], words: list[Word]) -> DiarizationResult:
    """Load cached turns and re-apply them to fresh ASR words."""
    turns = list(data.get("turns") or [])
    assigned = assign_words_to_turns(words, turns)
    speakers = sorted({word.speaker for word in assigned})
    return DiarizationResult(
        turns=turns,
        words=assigned,
        speakers=speakers,
        backend=str(data.get("backend", "cache")),
        warnings=list(data.get("warnings") or []),
    )


def overlap_s(word: Word, turn: dict[str, Any]) -> float:
    """Overlap in seconds between a word and a speaker turn."""
    return max(0.0, min(word.end, float(turn["end"])) - max(word.start, float(turn["start"])))


def distance_s(word: Word, turn: dict[str, Any]) -> float:
    """Distance from the word midpoint to a turn interval."""
    start = float(turn["start"])
    end = float(turn["end"])
    midpoint = (word.start + word.end) / 2
    if start <= midpoint <= end:
        return 0.0
    return min(abs(midpoint - start), abs(midpoint - end))


def assign_words_to_turns(
    words: Iterable[Word],
    turns: Iterable[dict[str, Any]],
) -> list[Word]:
    """Assign each word to the best overlapping speaker turn."""
    turn_list = list(turns)
    if not turn_list:
        return list(words)

    assigned: list[Word] = []
    for word in words:
        best = min(
            turn_list,
            key=lambda turn: (-overlap_s(word, turn), distance_s(word, turn)),
        )
        assigned.append(
            Word(
                start=word.start,
                end=word.end,
                text=word.text,
                speaker=str(best.get("speaker", "UNKNOWN")),
                confidence=word.confidence,
            )
        )
    return assigned


def manual_turns(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Read optional ``diarization.manual_turns`` entries from config."""
    result: list[dict[str, Any]] = []
    for item in get(config, "diarization.manual_turns", []) or []:
        result.append(
            {
                "start": float(item["start"]),
                "end": float(item["end"]),
                "speaker": str(item["speaker"]),
            }
        )
    return result


def _run_pyannote(
    input_wav: str | Path,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run pyannote and return normalised turns plus speaker IDs."""
    from pyannote.audio import Pipeline

    token_env = str(get(config, "diarization.token_env", "HF_TOKEN"))
    token = os.environ.get(token_env)
    if not token:
        raise RuntimeError(f"{token_env} is not set")

    model = str(
        get(config, "diarization.model", "pyannote/speaker-diarization-community-1", )
    )
    with model_download("Diarization model", model, "~100 MB"):
        pipeline = Pipeline.from_pretrained(model, token=token)
    if pipeline is None:
        raise RuntimeError(f"Could not load pyannote model: {model}")

    kwargs: dict[str, Any] = {}
    num_speakers = get(config, "diarization.num_speakers", None)
    if num_speakers is not None:
        kwargs["num_speakers"] = int(num_speakers)
    else:
        for key, dotted in (
            ("min_speakers", "diarization.min_speakers"),
            ("max_speakers", "diarization.max_speakers"),
        ):
            value = get(config, dotted, None)
            if value is not None:
                kwargs[key] = int(value)

    # pyannote 4.x uses torchcodec to read file paths. Its native library often
    # fails to load on Windows, so decode with soundfile and pass a waveform.
    try:
        import soundfile as sf
        import torch

        audio, sample_rate = sf.read(str(input_wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        waveform = {
            "waveform": torch.from_numpy(audio).unsqueeze(0),
            "sample_rate": int(sample_rate),
        }
        output = pipeline(waveform, **kwargs)
    except (ImportError, RuntimeError, OSError, TypeError):
        output = pipeline(str(input_wav), **kwargs)

    iterator = getattr(output, "speaker_diarization", None)
    if iterator is None:
        itertracks = getattr(output, "itertracks", None)
        if itertracks is None:
            raise RuntimeError("pyannote output has no speaker turns")
        iterator = itertracks(yield_label=True)

    turns: list[dict[str, Any]] = []
    for turn, speaker in iterator:
        turns.append(
            {
                "start": round(float(turn.start), 3),
                "end": round(float(turn.end), 3),
                "speaker": str(speaker),
            }
        )
    speakers = sorted({turn["speaker"] for turn in turns})
    return turns, speakers


def assign_speakers(
    input_wav: str | Path,
    words: list[Word],
    config: dict[str, Any],
    *,
    cache_path: str | Path | None = None,
) -> DiarizationResult:
    """Diarize a WAV and attach speaker IDs to ASR words."""
    if cache_path is not None:
        cached = Path(cache_path)
        if cached.exists():
            return diarization_from_dict(read_json(cached), words)

    warnings: list[str] = []
    fallback_turns = manual_turns(config)
    backend = "manual"

    if not get(config, "diarization.enabled", True):
        warnings.append("Diarization disabled; words stay labelled UNKNOWN.")
        fallback_turns = []
    else:
        try:
            fallback_turns, _ = _run_pyannote(input_wav, config)
            backend = "pyannote"
        except Exception as exc:  # noqa: BLE001 - token/model issues must not block Phase 1
            warnings.append(
                f"pyannote diarization unavailable ({exc}); "
                "using manual turns when configured."
            )

    assigned = assign_words_to_turns(words, fallback_turns)
    speakers = sorted({word.speaker for word in assigned})

    if backend != "pyannote" and not fallback_turns:
        warnings.append("No speaker turns available; all words stay UNKNOWN.")

    return DiarizationResult(
        turns=fallback_turns,
        words=assigned,
        speakers=speakers,
        backend=backend,
        warnings=warnings,
    )
