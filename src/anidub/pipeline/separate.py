"""Dialogue/BGM separation stage.

Phase 1: ONNX MDX-Net Voc_FT via ``audio-separator``. The model is downloaded on
first use and cached under the configured ``separation.model_dir``. If the extra
is missing or separation fails, the source WAV is used unchanged so later stages
can still run on CPU.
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
from anidub.utils.download import model_download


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
    but tools like audio-separator probe for ``ffmpeg``/``ffmpeg.exe`` specifically.
    A copy with the canonical name is placed in a temp directory on PATH.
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
    model = str(get(config, "separation.model_filename", "UVR-MDX-NET-Voc_FT.onnx"))

    if not get(config, "separation.enabled", True) or get(
        config, "separation.backend", ""
    ) == "none":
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
        return SeparationResult(
            vocals=vocals_target,
            bg=bg_target if bg_target.exists() else None,
            model=model,
            warnings=["Reusing cached separation outputs."],
        )

    prepend_ffmpeg_to_path()
    model_dir = resolve_path(str(get(config, "separation.model_dir", ".cache/anidub/models")))
    model_dir.mkdir(parents=True, exist_ok=True)

    try:
        from audio_separator.separator import Separator
    except ImportError:
        warnings.append(
            "audio-separator is not installed; run 'uv sync --extra separate'. "
            "Using the source WAV for ASR."
        )
        return SeparationResult(
            vocals=source,
            bg=None,
            model=model,
            separated=False,
            warnings=warnings,
        )

    try:
        desired = {
            "output_dir": str(directory),
            "model_file_dir": str(model_dir),
            "output_format": str(get(config, "separation.output_format", "WAV")),
            "use_soundfile": True,
        }
        accepted = inspect.signature(Separator.__init__).parameters
        kwargs = {key: value for key, value in desired.items() if key in accepted}
        separator = Separator(**kwargs)
        with model_download("Separation model", model, "~170 MB ONNX"):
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
                path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
            resolved.append(path)

        raw_vocals, raw_bgm = pick_stems([str(item) for item in resolved])
        vocals = _copy_to_workspace(raw_vocals, vocals_target)
        bg = _copy_to_workspace(raw_bgm, bg_target) if raw_bgm is not None else None
    except Exception as exc:  # noqa: BLE001 - a failed separation must not block ASR
        warnings.append(f"Separation failed ({exc}); using the source WAV for ASR.")
        return SeparationResult(
            vocals=source,
            bg=None,
            model=model,
            separated=False,
            warnings=warnings,
        )

    if bg is None:
        warnings.append("The separator returned no backing stem; BGM bed is unavailable.")
    return SeparationResult(vocals=vocals, bg=bg, model=model, warnings=warnings)
