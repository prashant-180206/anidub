from anidub.config import apply_overrides, get, load_config


def test_load_default_config() -> None:
    config = load_config("configs/default.yaml")
    assert get(config, "source.language") == "en"
    assert get(config, "output.style") == "devanagari"
    assert get(config, "output.write_roman") is False
    assert get(config, "tts.no_voice_cloning") is True
    assert get(config, "separation.backend") == "demucs"
    assert get(config, "separation.fallback_backend") == "onnx_mdx_net_voc_ft_int8"


def test_apply_overrides() -> None:
    config = load_config("configs/default.yaml")
    updated = apply_overrides(config, {"diarization.num_speakers": 4})
    assert get(updated, "diarization.num_speakers") == 4
    assert get(config, "diarization.num_speakers") is None
