import json
from pathlib import Path

from anidub.config import load_config
from anidub.models import Transcript, Word
from anidub.pipeline import orchestrator
from anidub.pipeline.diarize import DiarizationResult, assign_words_to_turns
from anidub.pipeline.orchestrator import requested_phases
from anidub.pipeline.separate import SeparationResult


def test_phase1_pipeline_writes_expected_artifacts(tmp_path, monkeypatch) -> None:
    config = load_config("configs/default.yaml")
    config["project"]["work_dir"] = str(tmp_path)
    config["asr"]["compare_with_source"] = False

    monkeypatch.setattr(orchestrator, "extract_wav", lambda src, dst, **kw: Path(dst))

    def fake_separate(src, workspace, cfg, **kw):
        return SeparationResult(
            vocals=Path(src),
            bg=None,
            model="fake-separator",
            separated=False,
            warnings=["separation skipped in test"],
        )

    words = [Word(0.0, 0.4, "hello"), Word(0.45, 0.9, "world")]

    def fake_transcribe(wav, cfg, **kw):
        return Transcript(
            text="hello world",
            words=words,
            language="en",
            model="fake-asr",
            duration=1.0,
        )

    turns = [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]

    def fake_diarize(wav, incoming_words, cfg, **kw):
        assigned = assign_words_to_turns(incoming_words, turns)
        return DiarizationResult(
            turns=turns,
            words=assigned,
            speakers=["SPEAKER_00"],
            backend="fake-diarizer",
        )

    monkeypatch.setattr(orchestrator, "separate_dialogue", fake_separate)
    monkeypatch.setattr(orchestrator, "transcribe", fake_transcribe)
    monkeypatch.setattr(orchestrator, "assign_speakers", fake_diarize)

    result = orchestrator.run_pipeline("fake-input.mp4", "phase1-test", config)

    workspace = Path(result["workspace"])
    expected = {
        "asr.json",
        "diarization.json",
        "lines.en.json",
        "lines.en.srt",
        "lines.en.ass",
        "manifest.json",
        "qc_report.json",
    }
    assert expected <= {path.name for path in workspace.iterdir()}

    manifest = json.loads((workspace / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["lines"][0]["text_en"] == "hello world"
    assert manifest["lines"][0]["speaker"] == "SPEAKER_00"
    assert manifest["speakers"]["SPEAKER_00"] == "hf_alpha"

    lines = json.loads((workspace / "lines.en.json").read_text(encoding="utf-8"))
    assert len(lines) == 1

    qc = json.loads((workspace / "qc_report.json").read_text(encoding="utf-8"))
    assert qc["phase"] == "phase1"
    assert qc["word_count"] == 2
    assert qc["line_count"] == 1
    assert "separation skipped in test" in qc["warnings"]

    assert result["completed"] == list(orchestrator.PHASE1_COMPLETED)
    assert "translate" in result["pending"]


def test_requested_phases() -> None:
    assert requested_phases({}) == [1]
    assert requested_phases({"pipeline": {"phases": [2, 1, 2]}}) == [1, 2]
    assert requested_phases({"pipeline": {"phases": "1,2,3,4"}}) == [1, 2, 3, 4]
