from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path

import click

from anidub import __version__
from anidub.config import load_config
from anidub.env import ROOT as ENV_ROOT
from anidub.env import mask_token
from anidub.pipeline.batch import run_batch
from anidub.pipeline.ingest import probe_media
from anidub.pipeline.orchestrator import create_episode_workspace, run_pipeline, stage_table
from anidub.pipeline.prefetch import prefetch_phase1
from anidub.pipeline.review import launch_reviewer
from anidub.pipeline.studio import launch_studio
from anidub.utils.logging import console, status

ROOT = Path(__file__).resolve().parents[2]


def module_available(name: str) -> bool:
    """find_spec raises for dotted names whose parent package is missing."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError):
        return False


@click.group()
@click.version_option(version=__version__)
def cli() -> None:
    """AniDub: CPU-first English dub to Hindi (Devanagari) dub pipeline."""


@cli.command("check-env")
def check_env() -> None:
    """Check Python, uv, and optional dependency groups."""
    console.rule("[bold cyan]AniDub environment[/bold cyan]")
    status("Python", f"{sys.version.split()[0]} ({sys.executable})", sys.version_info >= (3, 11))
    status("Interpreter matches 3.11", "yes" if sys.version_info[:2] == (3, 11) else "no", sys.version_info[:2] == (3, 11))

    uv_path = shutil.which("uv") or shutil.which("uv.exe")
    if not uv_path:
        scoop_uv = Path.home() / "scoop" / "shims" / "uv.exe"
        if scoop_uv.exists():
            uv_path = str(scoop_uv)
    status("uv", uv_path or "not on PATH", bool(uv_path))
    if not uv_path:
        hint = (
            "scoop install uv"
            if sys.platform == "win32"
            else "see README.md for the WSL uv install"
        )
        console.print(f"[yellow]Hint:[/yellow] {hint}")

    ffmpeg_path = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if not ffmpeg_path and module_available("imageio_ffmpeg"):
        ffmpeg_path = "bundled via uv (install extra: audio)"
    status(
        "ffmpeg",
        ffmpeg_path or "missing - uv sync --extra audio, or install ffmpeg",
        bool(ffmpeg_path),
    )
    ffprobe_path = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    status(
        "ffprobe",
        ffprobe_path or "missing - probe falls back to bundled ffmpeg",
        bool(ffprobe_path),
    )
    for tool in ("rubberband", "espeak-ng"):
        path = shutil.which(tool)
        if sys.platform == "win32":
            hint = (
                "optional - ffmpeg atempo is used instead"
                if tool == "rubberband"
                else "optional - not required for Indic Parler-TTS"
            )
        else:
            hint = f"missing - sudo apt-get install -y {tool}"
        status(tool, path or hint, bool(path))

    optional_modules = {
        "audio": ("numpy", "soundfile", "imageio_ffmpeg"),
        "asr": ("faster_whisper",),
        "asr-npu": ("optimum.intel.openvino", "openvino"),
        "align": ("whisperx",),
        "diarize": ("pyannote.audio",),
        "separate": ("demucs", "audio_separator"),
        "separate-demucs": ("demucs",),
        "separate-onnx": ("audio_separator",),
        "separate-npu": ("audio_separator", "openvino"),
        "translate": ("transformers", "optimum"),
        "translate-npu": ("optimum.intel.openvino", "openvino"),
        "translate-toolkit": ("IndicTransToolkit",),
        "transliterate": ("indic_transliteration",),
        "transliterate-ai4bharat": ("ai4bharat_transliteration",),
        "tts": ("parler_tts", "transformers", "torch"),
        "tts-npu": ("optimum.intel.openvino", "openvino", "parler_tts"),
        "ui": ("gradio",),
    }
    console.rule("[bold cyan]Optional extras[/bold cyan]")
    for group, modules in optional_modules.items():
        found = [name for name in modules if module_available(name)]
        status(group, ", ".join(found) if found else "not installed", None)

    token = os.environ.get("HF_TOKEN")
    token_text = (
        f"{mask_token(token)} (from .env)"
        if token and (ENV_ROOT / ".env").exists()
        else mask_token(token)
    )
    status("HF_TOKEN", token_text, bool(token))
    if not token:
        console.print(
            "[yellow]Hint:[/yellow] copy .env.example to .env and set HF_TOKEN "
            "(needed for gated pyannote diarization models)."
        )
    try:
        from anidub.utils.device import resolve_ov_device
        ov = resolve_ov_device("NPU")
        status("OpenVINO device (preferred NPU)", ov, ov == "NPU")
    except Exception as exc:
        status("OpenVINO device (preferred NPU)", f"unavailable ({exc})", False)


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def probe(path: Path) -> None:
    """Show media metadata for an input clip."""
    info = probe_media(path)
    fmt = info.get("format", {})
    streams = info.get("streams", [])
    status("File", str(path))
    status("Duration", f"{float(fmt.get('duration', 0)):.2f}s")
    status("Size", f"{int(fmt.get('size', 0)) / 1_048_576:.1f} MiB")
    for stream in streams:
        codec_type = stream.get("codec_type", "unknown")
        codec = stream.get("codec_name", "?")
        channels = stream.get("channels", "")
        rate = stream.get("sample_rate", "")
        extra = f" {channels}ch {rate}Hz" if codec_type == "audio" else ""
        status(f"Stream {stream.get('index')}", f"{codec_type}: {codec}{extra}")


@cli.command("init-episode")
@click.argument("episode_id")
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
def init_episode(episode_id: str, config_path: str) -> None:
    """Create a deterministic workspace for an episode."""
    config = load_config(ROOT / config_path)
    workspace = create_episode_workspace(episode_id, config)
    status("Workspace", str(workspace), True)


@cli.command("plan")
def show_plan() -> None:
    """Print the local project plan."""
    click.echo((ROOT / "PLAN.md").read_text(encoding="utf-8"))


@cli.command("requests")
def show_requests() -> None:
    """Print CLI/API request examples."""
    click.echo((ROOT / "docs" / "requests.md").read_text(encoding="utf-8"))


@cli.command("stages")
def show_stages() -> None:
    """Show pipeline stage implementation status."""
    console.rule("[bold cyan]Pipeline stages[/bold cyan]")
    for name, state in stage_table():
        status(name, state)


@cli.command("prefetch-models")
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
def prefetch_models(config_path: str) -> None:
    """Download the Phase 1 separation and ASR models into the local cache."""
    config = load_config(ROOT / config_path)
    console.rule("[bold cyan]Phase 1 model prefetch[/bold cyan]")
    for name, state in prefetch_phase1(config).items():
        status(name, state)


@cli.command("run")
@click.argument("input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--episode", required=True, help="Episode/workspace id, e.g. sample-01")
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
@click.option("--force", is_flag=True, help="Recompute stages instead of reusing cached files.")
@click.option(
    "--phases",
    default=None,
    help="Override pipeline.phases, e.g. 1,2,3,4 for a full dub.",
)
def run(
    input_path: Path,
    episode: str,
    config_path: str,
    force: bool,
    phases: str | None,
) -> None:
    """Run the configured pipeline phases for a clip."""
    config = load_config(ROOT / config_path)
    if phases:
        config["pipeline"] = config.get("pipeline") or {}
        config["pipeline"]["phases"] = [
            int(item.strip()) for item in phases.split(",") if item.strip()
        ]
    result = run_pipeline(input_path, episode, config, force=force)
    console.rule("[bold cyan]Run summary[/bold cyan]")
    for key in ("episode_id", "workspace", "source_wav", "manifest", "qc_report"):
        status(key, str(result[key]))
    final_path = (result.get("artifacts") or {}).get("final")
    if final_path:
        status("final", str(final_path), True)
    status("Completed", ", ".join(result["completed"]), True)
    status("Pending", ", ".join(result["pending"]), None)
    for warning in result["warnings"]:
        status("Warning", warning, None)


@cli.command("batch")
@click.argument(
    "input_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option("--pattern", default="*", show_default=True, help="Glob for input clips.")
@click.option("--prefix", default="", help="Prefix for generated episode IDs.")
@click.option("--phases", default=None, help="Override pipeline.phases, e.g. 1,2,3,4.")
@click.option("--force", is_flag=True, help="Recompute stages for every clip.")
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
def batch(
    input_dir: Path,
    pattern: str,
    prefix: str,
    phases: str | None,
    force: bool,
    config_path: str,
) -> None:
    """Run the pipeline over every media file in a directory."""
    config = load_config(ROOT / config_path)
    phase_list = (
        [int(item.strip()) for item in phases.split(",") if item.strip()]
        if phases
        else None
    )
    result = run_batch(
        input_dir,
        config,
        pattern=pattern,
        prefix=prefix,
        phases=phase_list,
        force=force,
    )
    console.rule("[bold cyan]Batch summary[/bold cyan]")
    status("Clips", str(result["clip_count"]))
    status("Succeeded", str(result["succeeded"]), True)
    status("Failed", str(result["failed"]), not result["failed"])
    for item in result["results"]:
        final = (item.get("artifacts") or {}).get("final")
        status(item["episode_id"], final or item["workspace"], bool(final))
    for failure in result.get("failures", []):
        status(Path(failure["input"]).name, failure["error"], False)
    status("Summary", str(result["summary_path"]))


@cli.command("review")
@click.option("--episode", required=True, help="Episode/workspace id to review")
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
@click.option("--host", default=None, help="Override review.host")
@click.option("--port", default=None, type=int, help="Override review.port")
def review(episode: str, config_path: str, host: str | None, port: int | None) -> None:
    """Open the Gradio reviewer for an episode manifest."""
    config = load_config(ROOT / config_path)
    workspace = create_episode_workspace(episode, config)
    launch_reviewer(workspace, config, host=host, port=port)


@cli.command("studio")
@click.option("--episode", required=True, help="Episode/workspace id")
@click.option("--input", "input_path", default=None, help="Input video/audio path")
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
@click.option("--host", default=None, help="Override review.host")
@click.option("--port", default=None, type=int, help="Override review.port")
def studio(episode: str, input_path: str | None, config_path: str, host: str | None, port: int | None) -> None:
    """Open the step-by-step dubbing studio UI."""
    launch_studio(episode, ROOT / config_path, input_path=input_path, host=host, port=port)
