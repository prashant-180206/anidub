"""Final mixing and video mux stage.

Phase 4: place the dub on the absolute timeline, duck or remove the BGM bed,
loudness-normalise, and mux with ``-c:v copy`` when a video stream exists.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from anidub.config import get
from anidub.pipeline.ingest import probe_media, require_ffmpeg


@dataclass(slots=True)
class MixResult:
    output: Path
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"output": str(self.output), "warnings": self.warnings}


def _has_video(path: str | Path) -> bool:
    try:
        info = probe_media(path)
    except Exception:  # noqa: BLE001 - assume audio-only when probing fails
        return False
    return any(stream.get("codec_type") == "video" for stream in info.get("streams", []))


def _mix_dub_with_bgm(dub_wav: Path, bg_wav: Path, db: float, target: Path) -> Path:
    dub, rate = sf.read(str(dub_wav), dtype="float32")
    bg, bg_rate = sf.read(str(bg_wav), dtype="float32")

    # Flatten to mono before resampling: np.interp requires 1-D input.
    if dub.ndim > 1:
        dub = dub.mean(axis=1)
    if bg.ndim > 1:
        bg = bg.mean(axis=1)

    if bg_rate != rate:
        count = max(1, round(len(bg) * rate / bg_rate))
        axis_old = np.linspace(0, len(bg) - 1, len(bg))
        axis_new = np.linspace(0, len(bg) - 1, count)
        bg = np.interp(axis_new, axis_old, bg).astype(np.float32)

    length = max(len(dub), len(bg))
    dub = np.pad(dub, (0, max(0, length - len(dub))))
    bg = np.pad(bg, (0, max(0, length - len(bg))))[:length]
    mixed = dub[:length] + bg * (10 ** (db / 20))

    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.99:
        mixed *= 0.99 / peak
    sf.write(str(target), mixed, rate)
    return target


def mix_and_mux(
    input_video: str | Path,
    dub_wav: str | Path,
    bg_wav: str | Path | None,
    output: str | Path,
    config: dict[str, Any],
) -> MixResult:
    """Produce the final audio/video file."""
    ffmpeg = require_ffmpeg()
    warnings: list[str] = []
    dub = Path(dub_wav)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)

    work_dir = target.parent
    audio_source = dub
    mode = str(get(config, "separation.mode", "duck_bgm"))
    if bg_wav is not None and Path(bg_wav).exists() and mode != "remove_bgm":
        duck_db = float(get(config, "separation.bg_duck_db", -22))
        audio_source = _mix_dub_with_bgm(
            dub, Path(bg_wav), duck_db, work_dir / "mixed_audio.wav"
        )
    elif mode == "remove_bgm":
        warnings.append("BGM bed removed from the final mix.")

    normalised = work_dir / "final_audio.wav"
    loudness_command = [
        ffmpeg,
        "-y",
        "-i",
        str(audio_source),
        "-af",
        (
            f"loudnorm=I={get(config, 'mixing.target_lufs', -14)}:"
            f"TP={get(config, 'mixing.true_peak_dbtp', -1)}:LRA=11"
        ),
        str(normalised),
    ]
    subprocess.run(loudness_command, check=True, capture_output=True, text=True)

    if _has_video(input_video):
        command = [
            ffmpeg,
            "-y",
            "-i",
            str(input_video),
            "-i",
            str(normalised),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            str(get(config, "mixing.output_codec", "aac")),
            "-b:a",
            str(get(config, "mixing.output_bitrate", "192k")),
            "-shortest",
            str(target),
        ]
    else:
        warnings.append("Input has no video stream; producing an audio-only file.")
        command = [
            ffmpeg,
            "-y",
            "-i",
            str(normalised),
            "-c:a",
            str(get(config, "mixing.output_codec", "aac")),
            "-b:a",
            str(get(config, "mixing.output_bitrate", "192k")),
            str(target),
        ]

    subprocess.run(command, check=True, capture_output=True, text=True)
    return MixResult(output=target, warnings=warnings)
