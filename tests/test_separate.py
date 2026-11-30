from pathlib import Path

from anidub.pipeline.separate import pick_stems


def test_pick_stems_from_uvr_names() -> None:
    outputs = [Path("/tmp/clip_vocals.wav"), Path("/tmp/clip_no_vocals.wav")]

    vocals, bg = pick_stems(outputs)

    assert vocals.name == "clip_vocals.wav"
    assert bg is not None
    assert bg.name == "clip_no_vocals.wav"


def test_pick_stems_generic_names() -> None:
    outputs = [Path("/tmp/vocals.wav"), Path("/tmp/bg.wav")]

    vocals, bg = pick_stems(outputs)

    assert vocals.name == "vocals.wav"
    assert bg is not None
    assert bg.name == "bg.wav"


def test_pick_stems_single_output() -> None:
    vocals, bg = pick_stems([Path("/tmp/vocals.wav")])
    assert vocals.name == "vocals.wav"
    assert bg is None
