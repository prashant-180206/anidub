import numpy as np
import soundfile as sf

from anidub.pipeline.mix import MixResult, _mix_dub_with_bgm


def test_mix_result_to_dict(tmp_path) -> None:
    result = MixResult(output=tmp_path / "final.mp4")
    assert result.to_dict()["output"].endswith("final.mp4")


def test_bgm_is_ducked(tmp_path) -> None:
    dub = tmp_path / "dub.wav"
    bg = tmp_path / "bg.wav"
    target = tmp_path / "mixed.wav"
    sf.write(dub, np.zeros(100, dtype=np.float32), 100)
    sf.write(bg, np.ones(100, dtype=np.float32), 100)

    _mix_dub_with_bgm(dub, bg, -20.0, target)

    mixed, _ = sf.read(target, dtype="float32")
    assert abs(float(mixed[0]) - 0.1) < 0.02
