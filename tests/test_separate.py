import json
import sys
import types
from pathlib import Path

from anidub.config import load_config
from anidub.pipeline import separate
from anidub.pipeline.separate import pick_stems


def _write_stems(directory: Path, *, include_bg: bool = True) -> tuple[Path, Path | None]:
    directory.mkdir(parents=True, exist_ok=True)
    vocals = directory / "vocals.wav"
    vocals.write_bytes(b"vocals")
    bg = None
    if include_bg:
        bg = directory / "bg.wav"
        bg.write_bytes(b"bg")
    return vocals, bg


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


def test_demucs_backend_builds_vocals_and_backing_stems(tmp_path, monkeypatch) -> None:
    saved: dict[str, int] = {}

    class FakeTensor:
        def __init__(self, value: int) -> None:
            self.value = value

        def clone(self) -> "FakeTensor":
            return FakeTensor(self.value)

        def __add__(self, other: "FakeTensor") -> "FakeTensor":
            return FakeTensor(self.value + other.value)

    class FakeSeparator:
        samplerate = 44100

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def separate_audio_file(self, source):
            stems = {
                "drums": FakeTensor(1),
                "bass": FakeTensor(2),
                "other": FakeTensor(3),
                "vocals": FakeTensor(10),
            }
            return FakeTensor(16), stems

    def fake_save_audio(tensor, path, samplerate, bits_per_sample) -> None:
        saved[Path(path).name] = tensor.value

    fake_api = types.ModuleType("demucs.api")
    fake_api.Separator = FakeSeparator
    fake_api.save_audio = fake_save_audio
    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))
    monkeypatch.setitem(sys.modules, "demucs.api", fake_api)

    config = load_config("configs/default.yaml")
    warnings: list[str] = []

    result = separate._run_demucs(
        tmp_path / "source.wav", tmp_path, config, warnings
    )

    assert result is not None
    assert result[2:] == ("demucs", "htdemucs")
    assert saved == {"vocals.wav": 10, "bg.wav": 6}
    assert warnings == []


def test_demucs_is_the_default_backend(tmp_path, monkeypatch) -> None:
    config = load_config("configs/default.yaml")
    calls: list[str] = []

    def fake_demucs(source, directory, cfg, warnings):
        calls.append("demucs")
        vocals, bg = _write_stems(Path(directory))
        return vocals, bg, "demucs", "htdemucs"

    monkeypatch.setattr(separate, "_run_demucs", fake_demucs)

    result = separate.separate_dialogue(
        tmp_path / "source.wav", tmp_path / "work", config
    )

    assert calls == ["demucs"]
    assert result.separated is True
    assert result.model == "htdemucs"
    metadata = json.loads((tmp_path / "work" / "separation.json").read_text())
    assert metadata["requested_backend"] == "demucs"
    assert metadata["backend"] == "demucs"


def test_falls_back_to_audio_separator_when_demucs_fails(tmp_path, monkeypatch) -> None:
    config = load_config("configs/default.yaml")
    calls: list[str] = []

    def fake_demucs(source, directory, cfg, warnings):
        calls.append("demucs")
        warnings.append("Demucs is not installed.")

    def fake_audio_separator(source, directory, cfg, warnings):
        calls.append("audio_separator")
        vocals, bg = _write_stems(Path(directory))
        return vocals, bg, "audio_separator", "UVR-MDX-NET-Voc_FT.onnx"

    monkeypatch.setattr(separate, "_run_demucs", fake_demucs)
    monkeypatch.setattr(separate, "_run_audio_separator", fake_audio_separator)

    result = separate.separate_dialogue(
        tmp_path / "source.wav", tmp_path / "work", config
    )

    assert calls == ["demucs", "audio_separator"]
    assert result.separated is True
    assert result.model == "UVR-MDX-NET-Voc_FT.onnx"
    assert any("fallback" in warning for warning in result.warnings)
    metadata = json.loads((tmp_path / "work" / "separation.json").read_text())
    assert metadata["requested_backend"] == "demucs"
    assert metadata["backend"] == "audio_separator"


def test_cache_is_invalidated_when_backend_changes(tmp_path, monkeypatch) -> None:
    config = load_config("configs/default.yaml")
    workspace = tmp_path / "work"
    calls: list[str] = []

    def fake_demucs(source, directory, cfg, warnings):
        calls.append("demucs")
        vocals, bg = _write_stems(Path(directory))
        return vocals, bg, "demucs", "htdemucs"

    def fake_audio_separator(source, directory, cfg, warnings):
        calls.append("audio_separator")
        vocals, bg = _write_stems(Path(directory))
        return vocals, bg, "audio_separator", "UVR-MDX-NET-Voc_FT.onnx"

    monkeypatch.setattr(separate, "_run_demucs", fake_demucs)
    monkeypatch.setattr(separate, "_run_audio_separator", fake_audio_separator)

    separate.separate_dialogue(tmp_path / "source.wav", workspace, config)
    assert calls == ["demucs"]

    config["separation"]["backend"] = "onnx_mdx_net_voc_ft_int8"
    result = separate.separate_dialogue(tmp_path / "source.wav", workspace, config)
    assert calls == ["demucs", "audio_separator"]
    assert result.separated is True

    # A second run with the same backend must reuse the cached stems.
    result = separate.separate_dialogue(tmp_path / "source.wav", workspace, config)
    assert calls == ["demucs", "audio_separator"]
    assert result.warnings == ["Reusing cached separation outputs."]
