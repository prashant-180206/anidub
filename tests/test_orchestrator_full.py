import json
from pathlib import Path

from anidub.config import load_config
from anidub.models import Transcript, Word
from anidub.pipeline import orchestrator
from anidub.pipeline.diarize import DiarizationResult, assign_words_to_turns
from anidub.pipeline.mix import MixResult
from anidub.pipeline.separate import SeparationResult
from anidub.pipeline.timing import TimingResult
from anidub.pipeline.translate import TranslationResult
from anidub.pipeline.tts import TTSResult


def test_full_pipeline_connects_all_phases(tmp_path, monkeypatch) -> None:
    config = load_config("configs/default.yaml")
    config["pipeline"]["phases"] = [1, 2, 3, 4]
    config["project"]["work_dir"] = str(tmp_path)
    config["asr"]["compare_with_source"] = False

    monkeypatch.setattr(
        orchestrator, "extract_wav", lambda src, dst, **kw: Path(dst)
    )

    words = [Word(0.0, 0.4, "hello"), Word(0.45, 0.9, "world")]
    turns = [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]

    def fake_separate(src, workspace, cfg, **kw):
        return SeparationResult(
            vocals=Path(src),
            bg=Path(workspace) / "bg.wav",
            model="fake-demucs",
            separated=True,
        )

    def fake_transcribe(wav, cfg, **kw):
        return Transcript(
            text="hello world",
            words=words,
            language="en",
            model="fake-asr",
            duration=1.0,
        )

    def fake_diarize(wav, incoming_words, cfg, **kw):
        assigned = assign_words_to_turns(incoming_words, turns)
        return DiarizationResult(
            turns=turns,
            words=assigned,
            speakers=["SPEAKER_00"],
            backend="fake-diarizer",
        )

    def fake_translate(lines, cfg, **kw):
        for line in lines:
            line.text_hi_dev = "नमस्ते दुनिया"
            line.text_hi_roman = "namaste duniya"
        return TranslationResult(lines=lines, backend="fake-translate")

    def fake_tts(lines, workspace, cfg, **kw):
        directory = Path(workspace) / "tts"
        directory.mkdir(parents=True, exist_ok=True)
        paths = {}
        for line in lines:
            path = directory / f"line_{line.id:04d}.wav"
            path.touch()
            paths[line.id] = path
        return TTSResult(paths=paths, voice_map={"SPEAKER_00": "hf_alpha"})

    def fake_timing(lines, workspace, cfg, tts_result, **kw):
        dub = Path(workspace) / "dub_only.wav"
        dub.touch()
        return TimingResult(lines=lines, dub_wav=dub)

    def fake_mix(input_video, dub_wav, bg_wav, output, cfg):
        Path(output).touch()
        return MixResult(output=Path(output))

    monkeypatch.setattr(orchestrator, "separate_dialogue", fake_separate)
    monkeypatch.setattr(orchestrator, "transcribe", fake_transcribe)
    monkeypatch.setattr(orchestrator, "assign_speakers", fake_diarize)
    monkeypatch.setattr(orchestrator, "translate_lines", fake_translate)
    monkeypatch.setattr(orchestrator, "synthesize_lines", fake_tts)
    monkeypatch.setattr(orchestrator, "fit_to_slots", fake_timing)
    monkeypatch.setattr(orchestrator, "mix_and_mux", fake_mix)

    result = orchestrator.run_pipeline("fake-input.mp4", "full-test", config)

    workspace = Path(result["workspace"])
    expected = {
        "lines.hinglish.json",
        "lines.hinglish.srt",
        "lines.hinglish.ass",
        "timing_result.json",
        "dub_only.wav",
        "final.mp4",
        "manifest.json",
        "qc_report.json",
    }
    assert expected <= {path.name for path in workspace.iterdir()}
    assert (workspace / "tts" / "tts_result.json").exists()
    assert set(result["completed"]) == {name for name, _ in orchestrator.STAGES}
    assert result["pending"] == []
    assert result["artifacts"]["final"].endswith("final.mp4")

    qc = json.loads((workspace / "qc_report.json").read_text(encoding="utf-8"))
    assert qc["phase"] == "phase1+phase2+phase3+phase4"
    assert qc["separation"]["model"] == "fake-demucs"
    assert "final" in qc["artifacts"]
