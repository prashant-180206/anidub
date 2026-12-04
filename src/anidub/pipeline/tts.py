"""Preset-voice TTS stage.

Phase 3: Kokoro-82M with fixed voices mapped per diarized speaker. There is no
voice cloning and no reference audio: the speaker ID selects a voice from the
configured arsenal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha1
from pathlib import Path
from typing import Any

import soundfile as sf

from anidub.config import get
from anidub.models import Line
from anidub.utils.cache import ensure_dir, read_json
from anidub.utils.download import model_download

DEFAULT_VOICE = "hf_alpha"


@dataclass(slots=True)
class TTSResult:
    paths: dict[int, Path]
    voice_map: dict[str, str]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice_map": self.voice_map,
            "warnings": self.warnings,
            "paths": {str(key): str(value) for key, value in self.paths.items()},
        }


def voice_for_speaker(speaker: str, config: dict[str, Any]) -> str:
    """Return the stable preset voice for a diarized speaker."""
    voice_map = get(config, "tts.speaker_voice_map", {}) or {}
    return str(voice_map.get(speaker, DEFAULT_VOICE))


def spoken_text(line: Line) -> str:
    """Pick the text sent to Kokoro.

    Kokoro's Hindi G2P phonemises Devanagari far more reliably than
    ITRANS-style Roman Hinglish (which needs a lossy transliteration step), so
    the Devanagari translation is preferred. Roman text is only a fallback for
    older caches and English is the last resort.
    """
    return line.text_hi_dev or line.text_hi_roman or line.text_en


def _audio_filename(line: Line, text: str, speed: float) -> str:
    """Stable filename so changed text or voice never reuses stale audio."""
    payload = f"{line.voice_id or ''}|{speed:.3f}|{text}"
    digest = sha1(payload.encode("utf-8")).hexdigest()[:10]
    return f"line_{line.id:04d}_{digest}.wav"


def line_audio_path(
    directory: str | Path,
    line: Line,
    text: str,
    speed: float,
) -> Path:
    return Path(directory) / _audio_filename(line, text, speed)


def load_tts_cache(
    path: str | Path,
    lines: list[Line],
    config: dict[str, Any] | None = None,
) -> TTSResult:
    """Restore voice assignments and fresh WAV paths from ``tts_result.json``.

    Cached paths are only accepted when their content hash matches the current
    spoken text, voice, and speed. This is what forces audio generated from old
    Roman text to be replaced after switching the voice model to Devanagari.
    """
    cfg = config or {}
    data = read_json(path)
    voice_map = {
        key: str(value) for key, value in (data.get("voice_map") or {}).items()
    }
    speed = float(get(cfg, "tts.speed", 1.0))
    by_id = {line.id: line for line in lines}
    paths: dict[int, Path] = {}
    for key, value in (data.get("paths") or {}).items():
        line_id = int(key)
        cached = Path(value)
        line = by_id.get(line_id)
        if line is None or not cached.exists():
            continue
        line.voice_id = voice_map.get(
            line.speaker, voice_for_speaker(line.speaker, cfg)
        )
        expected = line_audio_path(
            cached.parent, line, spoken_text(line), speed
        )
        if cached.name != expected.name:
            continue
        paths[line_id] = cached

    for line in lines:
        line.voice_id = voice_map.get(
            line.speaker, voice_for_speaker(line.speaker, cfg)
        )
    return TTSResult(
        paths=paths,
        voice_map=voice_map,
        warnings=list(data.get("warnings") or []),
    )


def synthesize_lines(
    lines: list[Line],
    workspace: str | Path,
    config: dict[str, Any],
) -> TTSResult:
    """Render one cached WAV per line using a preset Kokoro voice."""
    directory = ensure_dir(Path(workspace) / "tts")
    warnings: list[str] = []
    paths: dict[int, Path] = {}
    voice_map = {
        speaker: voice_for_speaker(speaker, config)
        for speaker in {line.speaker for line in lines}
    }

    pipeline = None
    speed = float(get(config, "tts.speed", 1.0))
    for line in lines:
        text = spoken_text(line)
        if not text.strip():
            continue
        line.voice_id = voice_map[line.speaker]
        target = line_audio_path(directory, line, text, speed)
        if target.exists():
            paths[line.id] = target
            continue

        try:
            if pipeline is None:
                from kokoro import KPipeline

                with model_download("Kokoro voice model", "hexgrad/Kokoro-82M", "~300 MB"):
                    pipeline = KPipeline(
                        lang_code=str(get(config, "tts.lang_code", "h"))
                    )
            chunks = pipeline(
                text,
                voice=line.voice_id,
                speed=speed,
            )
            audio_parts = [chunk[2] for chunk in chunks]
            if not audio_parts:
                raise RuntimeError("Kokoro produced no audio")

            if hasattr(audio_parts[0], "detach"):
                audio = audio_parts[0].detach().cpu().numpy()
                if len(audio_parts) > 1:
                    import numpy as np

                    audio = np.concatenate(
                        [part.detach().cpu().numpy() for part in audio_parts]
                    )
            else:
                import numpy as np

                audio = np.concatenate(audio_parts)

            sf.write(
                target,
                audio,
                int(get(config, "tts.sample_rate_hz", 24000)),
            )
            paths[line.id] = target
        except Exception as exc:  # noqa: BLE001 - TTS must not block subtitle output
            warnings.append(f"TTS failed for line {line.id}: {exc}")
            target.unlink(missing_ok=True)

    if not paths:
        warnings.append("No line audio was generated; timing and mixing are skipped.")

    return TTSResult(paths=paths, voice_map=voice_map, warnings=warnings)
