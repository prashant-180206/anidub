"""Preset-voice TTS stage.

Phase 3: Kokoro-82M with fixed voices mapped per diarized speaker. There is no
voice cloning and no reference audio: the speaker ID selects a voice from the
configured arsenal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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


def load_tts_cache(path: str | Path, lines: list[Line]) -> TTSResult:
    """Restore voice assignments and existing WAV paths from ``tts_result.json``."""
    data = read_json(path)
    paths = {
        int(key): Path(value)
        for key, value in (data.get("paths") or {}).items()
        if Path(value).exists()
    }
    voice_map = {
        key: str(value) for key, value in (data.get("voice_map") or {}).items()
    }
    for line in lines:
        line.voice_id = voice_map.get(line.speaker, voice_for_speaker(line.speaker, {}))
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
    for line in lines:
        text = line.text_hi_roman or line.text_en
        if not text.strip():
            continue
        target = directory / f"line_{line.id:04d}.wav"
        line.voice_id = voice_map[line.speaker]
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
                speed=float(get(config, "tts.speed", 1.0)),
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
