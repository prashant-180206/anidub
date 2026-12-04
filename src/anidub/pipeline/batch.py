"""Phase 5: batch processing for multiple clips."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from anidub.config import get
from anidub.pipeline.orchestrator import run_pipeline
from anidub.utils.cache import write_json

MEDIA_SUFFIXES = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".wav", ".flac", ".mp3", ".m4a"}


def discover_clips(input_dir: str | Path, pattern: str = "*") -> list[Path]:
    """Find media files in a directory, sorted for deterministic runs."""
    directory = Path(input_dir)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    return sorted(
        path
        for path in directory.glob(pattern)
        if path.is_file() and path.suffix.lower() in MEDIA_SUFFIXES
    )


def run_batch(
    input_dir: str | Path,
    config: dict[str, Any],
    *,
    pattern: str = "*",
    prefix: str = "",
    phases: list[int] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run the pipeline for every discovered clip and write a batch summary."""
    clips = discover_clips(input_dir, pattern)
    if not clips:
        raise FileNotFoundError(f"No media files matched {pattern!r} in {input_dir}")

    if phases is not None:
        config = dict(config)
        config["pipeline"] = dict(config.get("pipeline") or {})
        config["pipeline"]["phases"] = list(phases)

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for clip in clips:
        episode_id = f"{prefix}{clip.stem}" if prefix else clip.stem
        try:
            result = run_pipeline(clip, episode_id, config, force=force)
            results.append(
                {
                    "episode_id": episode_id,
                    "input": str(clip.resolve()),
                    "workspace": result["workspace"],
                    "completed": result["completed"],
                    "warnings": result["warnings"],
                    "artifacts": result.get("artifacts", {}),
                }
            )
        except Exception as exc:  # noqa: BLE001 - one bad clip must not stop the batch
            failures.append({"input": str(clip.resolve()), "error": str(exc)})

    workspace_root = Path(get(config, "project.work_dir", "work/episodes"))
    summary = {
        "input_dir": str(Path(input_dir).resolve()),
        "clip_count": len(clips),
        "succeeded": len(results),
        "failed": len(failures),
        "results": results,
        "failures": failures,
    }
    summary_path = write_json(workspace_root / "batch_summary.json", summary)
    summary["summary_path"] = str(summary_path.resolve())
    return summary
