from pathlib import Path

import pytest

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
