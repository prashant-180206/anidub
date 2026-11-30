from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def require_ffmpeg() -> str:
    """Return an ffmpeg executable path, preferring the system binary."""
    system = shutil.which("ffmpeg")
    if system:
        return system

    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg not found. Install with 'sudo apt-get install -y ffmpeg' "
            "or 'uv sync --extra audio' for a bundled binary."
        ) from exc

    return imageio_ffmpeg.get_ffmpeg_exe()


def require_ffprobe() -> str:
    """Return the system ffprobe executable path."""
    system = shutil.which("ffprobe")
    if system:
        return system
    raise RuntimeError(
        "ffprobe not found. Install with: sudo apt-get install -y ffmpeg"
    )


def _probe_with_ffmpeg(source: Path) -> dict[str, Any]:
    """Fallback probe using ffmpeg -i stderr when ffprobe is unavailable."""
    result = subprocess.run(
        [require_ffmpeg(), "-hide_banner", "-i", str(source)],
        check=False,
        capture_output=True,
        text=True,
    )
    text = result.stderr

    duration = 0.0
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if match:
        hours, minutes, seconds = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    streams: list[dict[str, Any]] = []
    for line in text.splitlines():
        stream_match = re.search(
            r"Stream\s+#(\d+):(\d+)[^\n]*?:\s*(Video|Audio|Subtitle|Data):\s*([^,\n]+)",
            line,
        )
        if not stream_match:
            continue
        file_index, _, kind, codec_name = stream_match.groups()
        stream: dict[str, Any] = {
            "index": int(file_index),
            "codec_type": kind.lower(),
            "codec_name": codec_name.strip().split()[0],
        }
        rate_match = re.search(r"(\d+)\s*Hz", line)
        channel_match = re.search(r"\b(mono|stereo|\d+\.\d+|[57]\.1)\b", line)
        if rate_match:
            stream["sample_rate"] = rate_match.group(1)
        if channel_match:
            label = channel_match.group(1)
            stream["channels"] = 1 if label == "mono" else 2 if label == "stereo" else label
        streams.append(stream)

    return {
        "format": {
            "duration": duration,
            "size": source.stat().st_size,
            "probe_source": "ffmpeg-stderr",
        },
        "streams": streams,
    }


def probe_media(path: str | Path) -> dict[str, Any]:
    """Return media metadata, using ffprobe when available."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input media not found: {source}")

    try:
        ffprobe = require_ffprobe()
    except RuntimeError:
        return _probe_with_ffmpeg(source)

    command = [
        ffprobe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(source),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def extract_wav(
    path: str | Path,
    output: str | Path,
    *,
    sample_rate: int = 48000,
    channels: int = 2,
) -> Path:
    """Extract a PCM WAV track from a video/audio file."""
    ffmpeg = require_ffmpeg()
    source = Path(path)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)

    command = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(target),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return target
