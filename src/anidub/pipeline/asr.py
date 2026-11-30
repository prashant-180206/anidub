"""ASR and word-timestamp stage.

Phase 1: ``faster-whisper`` with a CTranslate2 INT8 model on CPU. Word-level
timestamps are mandatory; sentence text is reconstructed from segment text.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from anidub.config import get, resolve_path
from anidub.models import Transcript, Word
from anidub.utils.cache import read_json
from anidub.utils.download import model_download


def words_from_segments(segments: Iterable[Any]) -> tuple[str, list[Word]]:
    """Convert faster-whisper segment objects into plain ``Word`` records."""
    texts: list[str] = []
    words: list[Word] = []

    for segment in segments:
        segment_text = str(getattr(segment, "text", "") or "").strip()
        if segment_text:
            texts.append(segment_text)

        for token in getattr(segment, "words", None) or []:
            token_text = str(getattr(token, "word", "") or "").strip()
            if not token_text:
                continue
            start = float(getattr(token, "start", 0.0) or 0.0)
            end = float(getattr(token, "end", start) or start)
            probability = getattr(token, "probability", None)
            confidence = float(probability) if probability is not None else 1.0
            words.append(
                Word(start=start, end=end, text=token_text, confidence=confidence)
            )

    return " ".join(texts), words


def transcript_from_dict(data: dict[str, Any]) -> Transcript:
    """Load a cached ``asr.json`` payload."""
    return Transcript(
        text=str(data.get("text", "")),
        words=[Word.from_dict(item) for item in data.get("words", [])],
        language=str(data.get("language", "en")),
        model=str(data.get("model", "")),
        duration=float(data.get("duration", 0.0)),
        warnings=list(data.get("warnings") or []),
    )


def transcribe(
    input_wav: str | Path,
    config: dict[str, Any],
    *,
    cache_path: str | Path | None = None,
) -> Transcript:
    """Transcribe a WAV file, reusing ``cache_path`` when it exists."""
    if cache_path is not None:
        cached = Path(cache_path)
        if cached.exists():
            return transcript_from_dict(read_json(cached))

    warnings: list[str] = []
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError(
            "faster-whisper is not installed; run 'uv sync --extra asr'."
        ) from None

    model_name = str(get(config, "asr.model", "small.en"))
    download_root = resolve_path(
        str(get(config, "asr.download_root", ".cache/anidub/whisper"))
    )
    download_root.mkdir(parents=True, exist_ok=True)

    with model_download("ASR model", model_name, "~500 MB for small.en"):
        model = WhisperModel(
            model_name,
            device=str(get(config, "asr.device", "cpu")),
            compute_type=str(get(config, "asr.compute_type", "int8")),
            cpu_threads=int(get(config, "asr.cpu_threads", 4)),
            download_root=str(download_root),
        )

    transcribe_kwargs: dict[str, Any] = {
        "language": str(get(config, "asr.language", "en")),
        "word_timestamps": bool(get(config, "asr.word_timestamps", True)),
        "vad_filter": bool(get(config, "asr.vad_filter", True)),
        "beam_size": int(get(config, "asr.beam_size", 5)),
    }
    try:
        segments, info = model.transcribe(str(input_wav), **transcribe_kwargs)
    except Exception:
        if not transcribe_kwargs["vad_filter"]:
            raise
        warnings.append("VAD filter failed; retrying transcription without VAD.")
        transcribe_kwargs["vad_filter"] = False
        segments, info = model.transcribe(str(input_wav), **transcribe_kwargs)
    text, words = words_from_segments(segments)

    if not words:
        warnings.append("ASR returned no word timestamps; check the input audio.")

    return Transcript(
        text=text,
        words=words,
        language=str(getattr(info, "language", "en") or "en"),
        model=model_name,
        duration=float(getattr(info, "duration", 0.0) or 0.0),
        warnings=warnings,
    )
