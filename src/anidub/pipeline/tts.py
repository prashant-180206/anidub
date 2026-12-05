"""Preset-voice TTS stage.

Phase 3: ai4bharat/indic-parler-tts with a fixed speaker voice and an
expressive description prompt. There is no voice cloning and no reference
audio: the speaker ID selects a configured voice (defaults to one voice).
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field
from hashlib import sha1
from pathlib import Path
from typing import Any

import soundfile as sf

from anidub.config import get
from anidub.models import Line
from anidub.utils.cache import ensure_dir, read_json
from anidub.utils.download import model_download

DEFAULT_VOICE = "Divya"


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
    """Pick the text sent to the TTS model.

    Indic Parler-TTS expects the translated Hindi text (Devanagari). Do NOT
    fall back to the original English source, otherwise the dub speaks the
    source language instead of the translation.
    """
    text = (line.text_hi_dev or "").strip()
    if text:
        return text
    roman = (line.text_hi_roman or "").strip()
    if roman:
        return roman
    return ""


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
    text to be replaced after switching the voice model or prompt.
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


def _build_description(voice: str, config: dict[str, Any]) -> str:
    """Build an expressive Indic Parler-TTS description prompt.

    The prompt uses control parameters (pitch, pace, expressivity, quality,
    environment) to add expressiveness, as supported by the model.
    """
    template = get(config, "tts.description_template")
    if template:
        return str(template).format(voice=voice)

    expressivity = str(get(config, "tts.expressivity", "very expressive and animated"))
    pace = str(get(config, "tts.pace", "moderate"))
    pitch = str(get(config, "tts.pitch", "slightly high"))
    environment = str(
        get(
            config,
            "tts.environment",
            "close-sounding with minimal background noise",
        )
    )
    return (
        f"{voice}'s voice is clear, {expressivity}, with a {pace} pace and "
        f"{pitch} pitch. The recording is of very high quality, in a "
        f"{environment}."
    )


def synthesize_lines(
    lines: list[Line],
    workspace: str | Path,
    config: dict[str, Any],
) -> TTSResult:
    """Render one cached WAV per line using a preset Indic Parler-TTS voice."""
    directory = ensure_dir(Path(workspace) / "tts")
    warnings: list[str] = []
    paths: dict[int, Path] = {}
    voice_map = {
        speaker: voice_for_speaker(speaker, config)
        for speaker in {line.speaker for line in lines}
    }

    model = None
    tokenizer = None
    description_tokenizer = None
    device = None
    speed = float(get(config, "tts.speed", 1.0))
    for line in lines:
        text = spoken_text(line)
        if not text.strip():
            continue
        if not (line.text_hi_dev or "").strip():
            # Avoid silently dubbing the original English when translation is missing.
            warnings.append(
                f"Line {line.id} has no Hindi translation; skipping TTS for this line."
            )
            continue
        line.voice_id = voice_map[line.speaker]
        target = line_audio_path(directory, line, text, speed)
        if target.exists():
            paths[line.id] = target
            continue

        try:
            if model is None:
                import torch
                from transformers import AutoTokenizer

                model_name = str(
                    get(config, "tts.model", "ai4bharat/indic-parler-tts")
                )
                requested_device = str(get(config, "tts.device", "NPU"))
                ov_device = "CPU"
                try:
                    from anidub.utils.device import resolve_ov_device
                    ov_device = resolve_ov_device(requested_device)
                except Exception:
                    ov_device = "CPU"

                token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
                # Parler-TTS has no stable OpenVINO runtime class in optimum-intel;
                # use torch on CPU/CUDA/XPU when available. NPU is selected for
                # OpenVINO-supported stages (ASR/translate/separation).
                device = "cpu"
                try:
                    if torch.cuda.is_available() and ov_device == "GPU":
                        device = "cuda:0"
                    elif hasattr(torch, "xpu") and torch.xpu.is_available() and ov_device in {"GPU", "NPU", "AUTO"}:
                        device = "xpu"
                except Exception:
                    device = "cpu"

                try:
                    from parler_tts import ParlerTTSForConditionalGeneration  # type: ignore[import-not-found]
                except Exception:  # pragma: no cover - fallback when parler_tts not installed
                    from transformers import ParlerTTSForConditionalGeneration

                note = f"~3.5 GB, device={device}"
                if requested_device.upper() == "NPU" and device == "cpu":
                    note += " (NPU requested; Parler-TTS runs on CPU/XPU torch backend)"

                with model_download("Indic Parler-TTS model", model_name, note):
                    model = ParlerTTSForConditionalGeneration.from_pretrained(
                        model_name, token=token
                    ).to(device)
                    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
                    description_tokenizer = AutoTokenizer.from_pretrained(
                        model.config.text_encoder._name_or_path, token=token
                    )

            assert tokenizer is not None
            assert description_tokenizer is not None
            assert model is not None
            assert device is not None

            description = _build_description(line.voice_id, config)
            description_inputs = description_tokenizer(
                description, return_tensors="pt"
            ).to(device)
            prompt_inputs = tokenizer(text, return_tensors="pt").to(device)

            generation = model.generate(
                input_ids=description_inputs.input_ids,
                attention_mask=description_inputs.attention_mask,
                prompt_input_ids=prompt_inputs.input_ids,
                prompt_attention_mask=prompt_inputs.attention_mask,
            )
            audio = generation.cpu().numpy().squeeze()
            sample_rate = int(
                get(config, "tts.sample_rate_hz", model.config.sampling_rate)
            )
            sf.write(target, audio, sample_rate)
            paths[line.id] = target
        except Exception as exc:  # noqa: BLE001 - TTS must not block subtitle output
            msg = f"TTS failed for line {line.id}: {exc}"
            warnings.append(msg)
            try:
                from anidub.utils.logging import console
                console.print(f"[red]- {msg}[/red]")
            except Exception:
                pass
            target.unlink(missing_ok=True)
            # If the backend is missing/misconfigured, fail fast with a clear message.
            if model is None:
                hint = (
                    "TTS backend unavailable. Install TTS deps (uv sync --extra tts) "
                    "and ensure HF_TOKEN has access to ai4bharat/indic-parler-tts "
                    "(accept the model terms on Hugging Face)."
                )
                warnings.append(hint)
                try:
                    from anidub.utils.logging import console
                    console.print(f"[yellow]Hint:[/yellow] {hint}")
                except Exception:
                    pass
                break

    if not paths:
        warnings.append("No line audio was generated; timing and mixing are skipped.")

    return TTSResult(paths=paths, voice_map=voice_map, warnings=warnings)
