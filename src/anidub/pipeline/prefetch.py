"""Download Phase 1 model weights so the first real run is predictable."""

from __future__ import annotations

import os
from typing import Any

from anidub.config import get, resolve_path
from anidub.pipeline.separate import DEMUCS_BACKENDS, prepend_ffmpeg_to_path
from anidub.utils.download import model_download


def _prefetch_demucs(config: dict[str, Any]) -> None:
    from demucs.pretrained import get_model

    model = str(get(config, "separation.demucs_model", "htdemucs"))
    with model_download("Separation model", f"Demucs {model}", "~80 MB"):
        get_model(model)


def _prefetch_audio_separator(config: dict[str, Any], model_dir) -> None:
    from audio_separator.separator import Separator

    model = str(get(config, "separation.model_filename", "UVR-MDX-NET-Voc_FT.onnx"))
    separator = Separator(
        output_dir=str(model_dir),
        model_file_dir=str(model_dir),
        use_soundfile=True,
    )
    with model_download("Separation model", model, "~170 MB ONNX"):
        separator.load_model(model_filename=model)


def prefetch_phase1(config: dict[str, Any]) -> dict[str, str]:
    """Best-effort download of the separation and ASR models."""
    results: dict[str, str] = {}

    model_dir = resolve_path(
        str(get(config, "separation.model_dir", ".cache/anidub/models"))
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    prepend_ffmpeg_to_path()
    backend = str(get(config, "separation.backend", "demucs") or "demucs").strip().lower()
    try:
        if backend in DEMUCS_BACKENDS:
            _prefetch_demucs(config)
            results["separation"] = "downloaded (demucs)"
        else:
            _prefetch_audio_separator(config, model_dir)
            results["separation"] = "downloaded (audio-separator)"
    except Exception as exc:  # noqa: BLE001 - prefetch is best-effort
        results["separation"] = f"skipped: {exc}"

    download_root = resolve_path(
        str(get(config, "asr.download_root", ".cache/anidub/whisper"))
    )
    download_root.mkdir(parents=True, exist_ok=True)
    try:
        from faster_whisper import WhisperModel

        with model_download("ASR model", str(get(config, "asr.model", "small.en")), "~500 MB"):
            WhisperModel(
                str(get(config, "asr.model", "small.en")),
                device=str(get(config, "asr.device", "cpu")),
                compute_type=str(get(config, "asr.compute_type", "int8")),
                download_root=str(download_root),
            )
        results["asr"] = "downloaded"
    except Exception as exc:  # noqa: BLE001 - prefetch is best-effort
        results["asr"] = f"skipped: {exc}"

    token_env = str(get(config, "diarization.token_env", "HF_TOKEN"))
    if os.environ.get(token_env):
        results["diarization"] = "downloads on first run via pyannote"
    else:
        results["diarization"] = f"skipped: {token_env} not set"
    return results
