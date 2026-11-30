"""Duration fitting and timeline assembly.

Phase 3: pitch-preserving stretch with ``rubberband`` when available, otherwise
FFmpeg ``atempo``. Speed stays inside the configured bounds and every rendered
line is placed on the absolute timeline into ``dub_only.wav``.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from anidub.config import get
from anidub.models import Line
from anidub.pipeline.ingest import require_ffmpeg
from anidub.pipeline.tts import TTSResult
from anidub.utils.cache import read_json


@dataclass(slots=True)
class TimingResult:
    lines: list[Line]
    dub_wav: Path | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dub_wav": str(self.dub_wav) if self.dub_wav is not None else None,
            "lines": [line.to_dict() for line in self.lines],
            "warnings": self.warnings,
        }


def resample_audio(data: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Linearly resample mono audio without an extra dependency."""
    if source_rate == target_rate or len(data) == 0:
        return data
    count = max(1, round(len(data) * target_rate / source_rate))
    old_axis = np.linspace(0, len(data) - 1, len(data))
    new_axis = np.linspace(0, len(data) - 1, count)
    return np.interp(new_axis, old_axis, data).astype(np.float32)


def stretch_audio(source: Path, target: Path, speed: float) -> Path:
    """Change playback speed while preserving pitch."""
    if abs(speed - 1.0) < 0.01:
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        return target

    rubberband = shutil.which("rubberband")
    if rubberband:
        command = [rubberband, "-t", f"{speed:.6f}", str(source), str(target)]
    else:
        command = [
            require_ffmpeg(),
            "-y",
            "-i",
            str(source),
            "-af",
            f"atempo={speed:.6f}",
            str(target),
        ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return target


def load_timing_cache(
    path: str | Path,
    lines: list[Line],
) -> TimingResult:
    """Restore fitted timings from ``timing_result.json``."""
    data = read_json(path)
    cached = {int(item["id"]): item for item in data.get("lines", [])}
    for line in lines:
        item = cached.get(line.id)
        if item is None:
            continue
        line.dub_start = item.get("dub_start")
        line.dub_end = item.get("dub_end")
        line.drift_ms = float(item.get("drift_ms", 0.0))
        line.meta.update(item.get("meta") or {})

    dub_value = data.get("dub_wav")
    dub_wav = Path(dub_value) if dub_value and Path(dub_value).exists() else None
    return TimingResult(
        lines=lines,
        dub_wav=dub_wav,
        warnings=list(data.get("warnings") or []),
    )


def fit_to_slots(
    lines: list[Line],
    workspace: str | Path,
    config: dict[str, Any],
    tts_result: TTSResult,
) -> TimingResult:
    """Fit each generated line to its subtitle slot and build the dub track.

    Lines are sped up as needed, then trimmed to ``slot + max_overrun_ms`` with a
    short fade so overlapping speech never stacks up on the timeline.
    """
    directory = Path(workspace) / "tts"
    directory.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    min_speed = float(get(config, "timing.min_speed", 0.82))
    max_speed = float(get(config, "timing.max_speed", 1.6))
    max_overrun_s = float(get(config, "timing.max_overrun_ms", 150)) / 1000.0
    crossfade_s = float(get(config, "timing.crossfade_ms", 20)) / 1000.0
    sample_rate = int(get(config, "tts.sample_rate_hz", 24000))
    fade_samples = max(1, int(crossfade_s * sample_rate))
    fitted: dict[int, np.ndarray] = {}

    for line in lines:
        source = tts_result.paths.get(line.id)
        if source is None or not source.exists():
            continue
        slot = line.duration
        if slot <= 0:
            warnings.append(f"Line {line.id} has no positive duration; skipping stretch.")
            continue

        info = sf.info(str(source))
        generated_duration = info.frames / float(info.samplerate)
        raw_speed = generated_duration / slot
        speed = min(max(raw_speed, min_speed), max_speed)
        target = directory / f"fitted_{line.id:04d}.wav"

        try:
            stretch_audio(source, target, speed)
            audio, file_rate = sf.read(str(target), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = resample_audio(audio, int(file_rate), sample_rate)
        except Exception as exc:  # noqa: BLE001 - keep the unstretched line
            warnings.append(f"Stretch failed for line {line.id}: {exc}")
            audio, file_rate = sf.read(str(source), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = resample_audio(audio, int(file_rate), sample_rate)
            target = source

        limit = max(1, round((slot + max_overrun_s) * sample_rate))
        if len(audio) > limit:
            audio = audio[:limit].copy()
            fade_start = max(0, limit - fade_samples)
            count = len(audio) - fade_start
            if count > 0:
                audio[fade_start:] *= np.linspace(1.0, 0.0, count, dtype=np.float32)
            warnings.append(
                f"Line {line.id} trimmed to slot after {speed:.2f}x stretch."
            )
            sf.write(str(target), audio, sample_rate)

        rendered_duration = len(audio) / sample_rate
        line.dub_start = round(line.start, 3)
        line.dub_end = round(line.start + rendered_duration, 3)
        line.drift_ms = round((rendered_duration - slot) * 1000, 1)
        line.meta["stretch_factor"] = round(speed, 4)
        line.meta["voice_id"] = line.voice_id
        fitted[line.id] = audio

    dub_path: Path | None = None
    if fitted:
        timeline_end = max(
            (max(line.end, line.dub_end or 0.0) for line in lines), default=0.0
        ) + 0.25
        buffer = np.zeros(int(timeline_end * sample_rate) + 1, dtype=np.float32)
        for line in lines:
            audio = fitted.get(line.id)
            if audio is None:
                continue
            start = max(0, round(line.start * sample_rate))
            end = min(len(buffer), start + len(audio))
            segment = audio[: end - start].copy()
            existing = buffer[start:end].copy()
            overlap = min(fade_samples, len(segment))
            if overlap > 1 and float(np.max(np.abs(existing[:overlap]))) > 1e-6:
                segment[:overlap] *= np.linspace(0.0, 1.0, overlap, dtype=np.float32)
                existing[:overlap] *= np.linspace(1.0, 0.0, overlap, dtype=np.float32)
            buffer[start:end] = existing + segment

        peak = float(np.max(np.abs(buffer))) if buffer.size else 0.0
        if peak > 0.99:
            buffer *= 0.99 / peak

        dub_path = Path(workspace) / "dub_only.wav"
        sf.write(str(dub_path), buffer, sample_rate)

    return TimingResult(lines=lines, dub_wav=dub_path, warnings=warnings)
