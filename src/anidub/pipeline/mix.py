"""Final mixing and video mux stage.

Phase 4: place the dub on the absolute timeline, duck or remove the BGM bed,
loudness-normalise, and mux with ``-c:v copy`` when a video stream exists.

The BGM level is matched *relative to the dub*.  A raw gain of ``-22 dB`` used
to be applied to an already quiet Demucs backing stem, which put the music
roughly 40 dB below the new dialogue and made it inaudible in the final MP4.
"""

from __future__ import annotations

import math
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


def _mono(data: np.ndarray) -> np.ndarray:
    """Flatten multi-channel audio to mono."""
    if data.ndim > 1:
        return data.mean(axis=1)
    return data


def _resample_linear(data: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or len(data) == 0:
        return data
    count = max(1, round(len(data) * target_rate / source_rate))
    old_axis = np.linspace(0, len(data) - 1, len(data))
    new_axis = np.linspace(0, len(data) - 1, count)
    return np.interp(new_axis, old_axis, data).astype(np.float32)


def _rms(data: np.ndarray) -> float:
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))


def _active_rms(data: np.ndarray, frame_size: int = 2048) -> float:
    """RMS of non-silent frames, so quiet tails do not inflate the gain."""
    if data.size == 0:
        return 0.0
    frame_size = min(frame_size, len(data))
    frames = data[: (len(data) // frame_size) * frame_size].reshape(-1, frame_size)
    if frames.size == 0:
        return _rms(data)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    peak = float(np.max(frame_rms))
    if peak <= 0.0:
        return 0.0
    active = frame_rms[frame_rms >= max(peak * 0.1, 1e-4)]
    if active.size == 0:
        return _rms(data)
    return float(np.sqrt(np.mean(np.square(active, dtype=np.float64))))


def _db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _mix_dub_with_bgm(
    dub_wav: Path,
    bg_wav: Path,
    db: float,
    target: Path,
    *,
    max_boost_db: float = 15.0,
) -> Path:
    """Mix the dub with BGM at ``db`` relative to the dialogue level.

    ``db=-12`` means the BGM is roughly 12 dB below the dub.  The gain is
    measured from the actual stems instead of being applied blindly to an
    already quiet separator output.  Boosting is capped by ``max_boost_db`` so
    a nearly silent backing stem is not amplified into noise.
    """
    dub, rate = sf.read(str(dub_wav), dtype="float32")
    bg, bg_rate = sf.read(str(bg_wav), dtype="float32")
    dub = _mono(dub)
    bg = _mono(bg)
    bg = _resample_linear(bg, int(bg_rate), int(rate))

    length = max(len(dub), len(bg))
    dub = np.pad(dub, (0, max(0, length - len(dub))))
    bg = np.pad(bg, (0, max(0, length - len(bg))))[:length]

    dub_level = _active_rms(dub)
    bg_level = _active_rms(bg)
    if dub_level > 1e-6 and bg_level > 1e-6:
        target_level = dub_level * _db_to_gain(db)
        gain_db = 20.0 * math.log10(target_level / bg_level)
        gain_db = min(gain_db, max_boost_db)
    else:
        # Silent dub (e.g. a unit test) or silent BGM: keep the literal gain.
        gain_db = db

    mixed = dub + bg * _db_to_gain(gain_db)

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
    output_rate = int(
        get(config, "mixing.output_sample_rate_hz", get(config, "source.sample_rate_hz", 48000))
    )
    if bg_wav is not None and Path(bg_wav).exists() and mode != "remove_bgm":
        if mode == "keep_bgm":
            bg_level_db = float(get(config, "mixing.bg_gain_db_keep", 0.0))
        else:
            bg_level_db = float(
                get(
                    config,
                    "mixing.bg_gain_db_ducked",
                    get(config, "separation.bg_duck_db", -12.0),
                )
            )
        max_boost_db = float(get(config, "mixing.bg_max_boost_db", 15.0))
        audio_source = _mix_dub_with_bgm(
            dub,
            Path(bg_wav),
            bg_level_db,
            work_dir / "mixed_audio.wav",
            max_boost_db=max_boost_db,
        )
    elif mode == "remove_bgm":
        warnings.append("BGM bed removed from the final mix.")
    else:
        warnings.append("No BGM stem available; mixing the dub on its own.")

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
        "-ar",
        str(output_rate),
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
            "-ar",
            str(output_rate),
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
            "-ar",
            str(output_rate),
            str(target),
        ]

    subprocess.run(command, check=True, capture_output=True, text=True)
    return MixResult(output=target, warnings=warnings)
