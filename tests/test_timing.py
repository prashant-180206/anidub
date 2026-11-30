import numpy as np
import soundfile as sf

from anidub.config import load_config
from anidub.models import Line
from anidub.pipeline.timing import fit_to_slots, resample_audio, stretch_audio
from anidub.pipeline.tts import TTSResult


def test_resample_audio_changes_length() -> None:
    data = np.ones(100, dtype=np.float32)
    resampled = resample_audio(data, 100, 200)
    assert len(resampled) == 200
    assert np.allclose(resampled, 1.0)


def test_stretch_audio_speed_one_copies(tmp_path) -> None:
    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    sf.write(source, np.zeros(240, dtype=np.float32), 24000)

    stretch_audio(source, target, 1.0)

    assert target.exists()
    assert sf.info(target).frames == 240


def test_fit_to_slots_builds_dub_track(tmp_path) -> None:
    config = load_config("configs/default.yaml")
    source = tmp_path / "line_0001.wav"
    sf.write(source, np.zeros(24000, dtype=np.float32), 24000)

    line = Line(id=1, start=1.0, end=2.0, speaker="SPEAKER_00", text_en="hello")
    result = fit_to_slots([line], tmp_path, config, TTSResult(paths={1: source}, voice_map={}))

    assert result.dub_wav is not None
    assert result.dub_wav.exists()
    assert line.dub_start == 1.0
    assert line.dub_end == 2.0
    assert abs(line.drift_ms) < 1.0
    assert line.meta["stretch_factor"] == 1.0
