"""Dialogue/BGM separation stage.

The default backend is Demucs v4 (``htdemucs``), which gives noticeably cleaner
vocals than the old ONNX MDX-Net fallback. Demucs is downloaded on first use and
cached by Hugging Face / torch hub. The ONNX MDX-Net backend via
``audio-separator`` is kept as an optional fallback (controlled by
``separation.fallback_backend``).

If every backend fails, the source WAV is used unchanged so later stages can
still run on CPU.
"""

from __future__ import annotations

import inspect
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anidub.config import get, resolve_path
from anidub.utils.cache import read_json, write_json
from anidub.utils.download import model_download

DEMUCS_BACKENDS = {"demucs", "demucs_v4", "htdemucs"}
AUDIO_SEPARATOR_BACKENDS = {
    "onnx_mdx_net_voc_ft_int8",
    "onnx_mdx_net",
    "audio_separator",
    "audio-separator",
    "mdx",
}
CACHE_METADATA = "separation.json"


@dataclass(slots=True)
class SeparationResult:
    vocals: Path
    bg: Path | None
    model: str
    separated: bool = True
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocals": str(self.vocals),
            "bg": str(self.bg) if self.bg is not None else None,
            "model": self.model,
            "separated": self.separated,
            "warnings": self.warnings,
        }


def prepend_ffmpeg_to_path() -> None:
    """Make the uv-bundled FFmpeg discoverable under its expected name.

    ``imageio-ffmpeg`` ships a versioned filename (e.g. ``ffmpeg-win64-v4.2.2.exe``),
    but tools like demucs/audio-separator probe for ``ffmpeg``/``ffmpeg.exe``
    specifically. A copy with the canonical name is placed in a temp directory on
    PATH.
    """
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]
    except ImportError:
        return

    exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    directory = exe.parent
    canonical = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    if exe.name.lower() != canonical:
        shim_dir = Path(tempfile.gettempdir()) / "anidub_ffmpeg"
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim = shim_dir / canonical
        if not shim.exists():
            shutil.copy2(exe, shim)
        directory = shim_dir

    directory_text = str(directory)
    current = os.environ.get("PATH", "").split(os.pathsep)
    if directory_text not in current:
        os.environ["PATH"] = directory_text + os.pathsep + os.environ.get("PATH", "")


def pick_stems(outputs: list[Path] | list[str]) -> tuple[Path, Path | None]:
    """Identify the vocal and backing stems from audio-separator output paths."""
    paths = [Path(item) for item in outputs]
    if not paths:
        raise ValueError("audio-separator returned no output files")

    vocals = next(
        (
            path
            for path in paths
            if "vocal" in path.stem.lower() and "no_vocal" not in path.stem.lower()
        ),
        None,
    )
    if vocals is None:
        vocals = paths[0]

    instrumental = next(
        (path for path in paths if "no_vocal" in path.stem.lower()),
        None,
    )
    if instrumental is not None:
        return vocals, instrumental

    backing = next((path for path in paths if path != vocals), None)
    return vocals, backing


def _copy_to_workspace(source: Path, target: Path) -> Path:
    if source.resolve() == target.resolve():
        return target
    shutil.copy2(source, target)
    return target


def _requested_backend(config: dict[str, Any]) -> str:
    backend = str(get(config, "separation.backend", "demucs") or "demucs")
    return backend.strip().lower() or "demucs"


def _backend_model_name(backend: str, config: dict[str, Any]) -> str:
    if backend in DEMUCS_BACKENDS:
        return str(get(config, "separation.demucs_model", "htdemucs"))
    if backend in AUDIO_SEPARATOR_BACKENDS:
        return str(get(config, "separation.model_filename", "UVR-MDX-NET-Voc_FT.onnx"))
    return backend


def _cache_matches(directory: Path, requested_backend: str) -> bool:
    metadata = directory / CACHE_METADATA
    if not metadata.exists():
        return False
    try:
        payload = read_json(metadata)
    except (OSError, ValueError):
        return False
    return str(payload.get("requested_backend", "")).strip().lower() == requested_backend


def _run_demucs(
    source: Path,
    directory: Path,
    config: dict[str, Any],
    warnings: list[str],
) -> tuple[Path, Path | None, str, str] | None:
    """Separate with Demucs v4 and write ``vocals.wav`` / ``bg.wav``."""
    try:
        from demucs.api import Separator, save_audio
    except ImportError:
        warnings.append(
            "Demucs is not installed; run 'uv sync --extra separate-demucs' "
            "(or 'uv sync --extra separate')."
        )
        return None

    model = str(get(config, "separation.demucs_model", "htdemucs"))
    device = str(get(config, "separation.demucs_device", "cpu"))
    shifts = int(get(config, "separation.demucs_shifts", 1))
    jobs = int(get(config, "separation.demucs_jobs", 0))

    try:
        with model_download("Separation model", f"Demucs {model}", "~80 MB"):
            separator = Separator(
                model=model,
                device=device,
                shifts=shifts,
                jobs=jobs,
                progress=True,
            )
        origin, stems = separator.separate_audio_file(source)
    except Exception as exc:  # noqa: BLE001 - a failed separation must not block ASR
        warnings.append(f"Demucs separation failed ({exc}).")
        return None

    vocals_stem = next(
        (
            stem
            for name, stem in stems.items()
            if name.strip().lower() in {"vocals", "vocal"}
        ),
        None,
    )
    if vocals_stem is None:
        warnings.append("Demucs returned no vocals stem; cannot separate dialogue.")
        return None

    backing_stems = [
        stem
        for name, stem in stems.items()
        if name.strip().lower() not in {"vocals", "vocal"}
    ]
    if backing_stems:
        bg_stem = backing_stems[0].clone()
        for stem in backing_stems[1:]:
            bg_stem += stem
    else:
        bg_stem = origin - vocals_stem

    vocals_target = directory / "vocals.wav"
    bg_target = directory / "bg.wav"
    try:
        save_audio(
            vocals_stem,
            str(vocals_target),
            samplerate=separator.samplerate,
            bits_per_sample=16,
        )
        save_audio(
            bg_stem,
            str(bg_target),
            samplerate=separator.samplerate,
            bits_per_sample=16,
        )
    except Exception as exc:  # noqa: BLE001 - a failed write must not block ASR
        warnings.append(f"Demucs could not write separated stems ({exc}).")
        return None

    return vocals_target, bg_target, "demucs", model


def _run_audio_separator(
    source: Path,
    directory: Path,
    config: dict[str, Any],
    warnings: list[str],
) -> tuple[Path, Path | None, str, str] | None:
    """Separate with ONNX MDX-Net via ``audio-separator`` (legacy fallback)."""
    try:
        from audio_separator.separator import Separator
    except ImportError:
        warnings.append(
            "audio-separator is not installed; run 'uv sync --extra separate'. "
            "Using the source WAV for ASR."
        )
        return None

    model = str(get(config, "separation.model_filename", "UVR-MDX-NET-Voc_FT.onnx"))
    model_dir = resolve_path(
        str(get(config, "separation.model_dir", ".cache/anidub/models"))
    )
    model_dir.mkdir(parents=True, exist_ok=True)

    try:
        desired = {
            "output_dir": str(directory),
            "model_file_dir": str(model_dir),
            "output_format": str(get(config, "separation.output_format", "WAV")),
            "use_soundfile": True,
        }
        # Prefer OpenVINO/NPU execution provider when requested.
        requested_device = str(get(config, "separation.device", "NPU")).upper()
        if requested_device in {"NPU", "GPU", "CPU", "AUTO"}:
            # audio-separator/onnxruntime provider naming
            provider_map = {
                "NPU": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
                "GPU": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
                "CPU": ["CPUExecutionProvider"],
                "AUTO": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
            }
            desired["inference_execution_provider"] = provider_map.get(requested_device, ["CPUExecutionProvider"])
            # Pass device type for OpenVINO EP where supported.
            ov_device = {"NPU": "NPU", "GPU": "GPU", "CPU": "CPU", "AUTO": "NPU"}.get(requested_device, "CPU")
            desired["provider_options"] = [{"device_type": ov_device, "precision": "FP16"}, {}]
        accepted = inspect.signature(Separator.__init__).parameters
        kwargs = {key: value for key, value in desired.items() if key in accepted}
        separator = Separator(**kwargs)
        with model_download("Separation model", model, f"~170 MB ONNX, device={get(config,'separation.device','NPU')}"):
            separator.load_model(model_filename=model)

        outputs = separator.separate(str(source))
        resolved: list[Path] = []
        for item in outputs:
            path = Path(str(item))
            if not path.is_absolute():
                candidates = [
                    directory / path,
                    model_dir / path.name,
                    Path.cwd() / path.name,
                ]
                path = next(
                    (candidate for candidate in candidates if candidate.exists()),
                    candidates[0],
                )
            resolved.append(path)

        raw_vocals, raw_bgm = pick_stems([str(item) for item in resolved])
        vocals = _copy_to_workspace(raw_vocals, directory / "vocals.wav")
        bg = _copy_to_workspace(raw_bgm, directory / "bg.wav") if raw_bgm is not None else None
    except Exception as exc:  # noqa: BLE001 - a failed separation must not block ASR
        warnings.append(f"ONNX separation failed ({exc}).")
        return None

    if bg is None:
        warnings.append("The separator returned no backing stem; BGM bed is unavailable.")
    return vocals, bg, "audio_separator", model


def _run_backend(
    backend: str,
    source: Path,
    directory: Path,
    config: dict[str, Any],
    warnings: list[str],
) -> tuple[Path, Path | None, str, str] | None:
    if backend in DEMUCS_BACKENDS:
        return _run_demucs(source, directory, config, warnings)
    if backend in AUDIO_SEPARATOR_BACKENDS:
        return _run_audio_separator(source, directory, config, warnings)
    warnings.append(f"Unknown separation backend '{backend}'.")
    return None


def separate_dialogue(
    input_wav: str | Path,
    workspace: str | Path,
    config: dict[str, Any],
    *,
    force: bool = False,
) -> SeparationResult:
    """Separate dialogue from BGM, caching ``vocals.wav`` / ``bg.wav``."""
    directory = Path(workspace)
    source = Path(input_wav)
    warnings: list[str] = []
    requested_backend = _requested_backend(config)

    if not get(config, "separation.enabled", True) or requested_backend == "none":
        return SeparationResult(
            vocals=source,
            bg=None,
            model="none",
            separated=False,
            warnings=["Separation disabled; using the source WAV for ASR."],
        )

    vocals_target = directory / "vocals.wav"
    bg_target = directory / "bg.wav"
    if vocals_target.exists() and not force:
        if _cache_matches(directory, requested_backend):
            cached_model = _backend_model_name(requested_backend, config)
            return SeparationResult(
                vocals=vocals_target,
                bg=bg_target if bg_target.exists() else None,
                model=cached_model,
                warnings=["Reusing cached separation outputs."],
            )
        warnings.append(
            "Cached separation used a different backend; recomputing with "
            f"'{requested_backend}'."
        )

    prepend_ffmpeg_to_path()

    result = _run_backend(requested_backend, source, directory, config, warnings)
    if result is None:
        fallback_backend = str(
            get(config, "separation.fallback_backend", "") or ""
        ).strip().lower()
        if fallback_backend and fallback_backend not in {"none", requested_backend}:
            warnings.append(
                f"Primary separation backend '{requested_backend}' failed; "
                f"trying fallback '{fallback_backend}'."
            )
            result = _run_backend(fallback_backend, source, directory, config, warnings)

    if result is None:
        warnings.append("Separation failed; using the source WAV for ASR.")
        return SeparationResult(
            vocals=source,
            bg=None,
            model=_backend_model_name(requested_backend, config),
            separated=False,
            warnings=warnings,
        )

    vocals, bg, actual_backend, model = result
    write_json(
        directory / CACHE_METADATA,
        {
            "requested_backend": requested_backend,
            "backend": actual_backend,
            "model": model,
        },
    )
    return SeparationResult(vocals=vocals, bg=bg, model=model, warnings=warnings)
