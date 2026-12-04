import json
from pathlib import Path

import pytest

from anidub.config import load_config
from anidub.pipeline import batch
from anidub.pipeline.batch import discover_clips


def test_discover_clips_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "b.mp4").touch()
    (tmp_path / "a.wav").touch()
    (tmp_path / "notes.txt").touch()

    clips = discover_clips(tmp_path)

    assert [clip.name for clip in clips] == ["a.wav", "b.mp4"]


def test_discover_clips_pattern(tmp_path: Path) -> None:
    (tmp_path / "ep1.mp4").touch()
    (tmp_path / "ep2.mkv").touch()

    clips = discover_clips(tmp_path, "*.mkv")

    assert [clip.name for clip in clips] == ["ep2.mkv"]


def test_discover_clips_rejects_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        discover_clips(tmp_path / "missing")


def test_batch_summary_reports_final_artifacts(tmp_path, monkeypatch) -> None:
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    (input_dir / "clip.mp4").touch()
    final_path = tmp_path / "episodes" / "clip" / "final.mp4"

    config = load_config("configs/default.yaml")
    config["project"]["work_dir"] = str(tmp_path / "episodes")

    def fake_run_pipeline(input_path, episode_id, cfg, *, force=False):
        return {
            "episode_id": episode_id,
            "workspace": str(tmp_path / "episodes" / episode_id),
            "completed": ["mix"],
            "warnings": [],
            "artifacts": {"final": str(final_path)},
        }

    monkeypatch.setattr(batch, "run_pipeline", fake_run_pipeline)

    result = batch.run_batch(input_dir, config, phases=[1, 2, 3, 4])

    assert result["succeeded"] == 1
    assert result["results"][0]["artifacts"]["final"] == str(final_path)

    summary = json.loads(Path(result["summary_path"]).read_text(encoding="utf-8"))
    assert summary["results"][0]["artifacts"]["final"] == str(final_path)
