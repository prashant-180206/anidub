"""ASR and word-timestamp stage.

Supports OpenVINO (NPU/GPU/CPU) via optimum-intel Whisper, with faster-whisper
as a fallback backend.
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


def _transcribe_openvino(input_wav: str | Path, config: dict[str, Any]) -> Transcript:
    """Transcribe using optimum-intel OpenVINO Whisper (NPU/GPU/CPU)."""
    from transformers import AutoProcessor, pipeline

    try:
        from optimum.intel.openvino import OVModelForSpeechSeq2Seq  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "OpenVINO ASR backend unavailable. Install: uv sync --extra asr-npu "
            "(optimum-intel[openvino])."
        ) from exc

    from anidub.utils.device import resolve_ov_device

    model_name = str(get(config, "asr.model", "openai/whisper-small.en"))
    device = resolve_ov_device(str(get(config, "asr.device", "NPU")))
    download_root = resolve_path(
        str(get(config, "asr.download_root", ".cache/anidub/whisper"))
    )
    download_root.mkdir(parents=True, exist_ok=True)

    with model_download("ASR model (OpenVINO)", model_name, f"device={device}"):
        model = OVModelForSpeechSeq2Seq.from_pretrained(
            model_name,
            export=True,
            device=device,
            cache_dir=str(download_root),
        )
        processor = AutoProcessor.from_pretrained(model_name, cache_dir=str(download_root))

    generate_kwargs = {
        "task": "transcribe",
        "language": str(get(config, "asr.language", "en")),
    }
    asr = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        generate_kwargs=generate_kwargs,
    )
    # Request word timestamps when supported; fall back to sentence timestamps.
    result = None
    warnings: list[str] = []
    try:
        result = asr(str(input_wav), return_timestamps="word")
    except Exception:
        try:
            result = asr(str(input_wav), return_timestamps=True)
            warnings.append("Word timestamps unavailable; used segment timestamps.")
        except Exception:
            result = asr(str(input_wav))
            warnings.append("Timestamps unavailable; produced text only.")

    text = str((result or {}).get("text", "") or "").strip()
    chunks = (result or {}).get("chunks") or []
    words: list[Word] = []
    for chunk in chunks:
        chunk_text = str(chunk.get("text", "") or "").strip()
        ts = chunk.get("timestamp") or (None, None)
        start = float(ts[0]) if ts and ts[0] is not None else 0.0
        end = float(ts[1]) if ts and len(ts) > 1 and ts[1] is not None else start
        if chunk_text:
            words.append(Word(start=start, end=max(end, start), text=chunk_text, confidence=1.0))

    duration = float(words[-1].end) if words else 0.0
    if not words and text:
        # Keep a single fallback line so downstream stages still work.
        words = [Word(start=0.0, end=0.0, text=text, confidence=1.0)]
        warnings.append("ASR returned no timestamps; used a single untimed segment.")

    return Transcript(
        text=text,
        words=words,
        language=str(get(config, "asr.language", "en")),
        model=f"{model_name} (openvino:{device})",
        duration=duration,
        warnings=warnings,
    )


def _transcribe_faster_whisper(input_wav: str | Path, config: dict[str, Any]) -> Transcript:
    """Transcribe using faster-whisper (CPU/CUDA)."""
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

    device = str(get(config, "asr.device", "cpu"))
    # faster-whisper doesn't support NPU; map to cpu.
    if device.strip().upper() in {"NPU", "AUTO"}:
        device = "cpu"
    compute_type = str(get(config, "asr.compute_type", "int8"))

    with model_download("ASR model", model_name, "~500 MB for small.en"):
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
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

    backend = str(get(config, "asr.backend", "openvino")).lower()
    if backend in {"openvino", "ov", "openvino_whisper", "npu"}:
        try:
            return _transcribe_openvino(input_wav, config)
        except Exception as exc:
            # Fall back to faster-whisper if OpenVINO path unavailable.
            warnings = [f"OpenVINO ASR failed ({exc}); falling back to faster-whisper."]
            result = _transcribe_faster_whisper(input_wav, config)
            result.warnings = warnings + result.warnings
            return result

    return _transcribe_faster_whisper(input_wav, config)
