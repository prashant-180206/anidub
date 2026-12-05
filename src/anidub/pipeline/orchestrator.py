from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from anidub.config import get
from anidub.models import EpisodeManifest, Line, Transcript
from anidub.pipeline.asr import transcribe
from anidub.pipeline.diarize import DiarizationResult, assign_speakers
from anidub.pipeline.ingest import extract_wav
from anidub.pipeline.merge_lines import merge_words
from anidub.pipeline.mix import mix_and_mux
from anidub.pipeline.separate import SeparationResult, separate_dialogue
from anidub.pipeline.subtitles import format_ass, format_srt
from anidub.pipeline.timing import fit_to_slots, load_timing_cache
from anidub.pipeline.translate import load_translation_cache, translate_lines
from anidub.pipeline.tts import load_tts_cache, spoken_text, synthesize_lines
from anidub.utils.cache import ensure_dir, write_json
from anidub.utils.metrics import word_error_rate

STAGES: list[tuple[str, str]] = [
    ("ingest", "implemented - ffmpeg WAV extraction"),
    ("separate", "implemented - ONNX MDX-Net Voc_FT (OpenVINO/NPU) + demucs fallback"),
    ("asr", "implemented - Whisper OpenVINO (NPU/GPU/CPU) with faster-whisper fallback"),
    ("diarize", "implemented - pyannote community-1 (torch CPU/XPU/CUDA; NPU not native)"),
    ("merge", "implemented - local word-to-line grouping"),
    ("translate", "implemented - IndicTrans2/NLLB OpenVINO (NPU/GPU/CPU)"),
    ("hinglish", "implemented - Hindi SRT/ASS/JSON writers"),
    ("tts", "implemented - Indic Parler-TTS preset voice (torch; NPU via OpenVINO not available)"),
    ("timing", "implemented - rubberband/atempo duration fit"),
    ("mix", "implemented - BGM duck + loudnorm + mux"),
    ("subtitles", "implemented - English SRT/ASS/JSON writers"),
]

PHASE1_COMPLETED = ("ingest", "separate", "asr", "diarize", "merge", "subtitles")


def stage_table() -> list[tuple[str, str]]:
    return list(STAGES)


def requested_phases(config: dict[str, Any]) -> list[int]:
    """Read ``pipeline.phases`` from config, accepting a list or comma string."""
    raw = get(config, "pipeline.phases", [1]) or [1]
    if isinstance(raw, str):
        values: list[int] = []
        for item in raw.split(","):
            if item.strip():
                values.append(int(item.strip()))
        raw = values
    return sorted({int(value) for value in raw})


def create_episode_workspace(episode_id: str, config: dict[str, Any]) -> Path:
    base = Path(get(config, "project.work_dir", "work/episodes"))
    workspace = ensure_dir(base / episode_id)
    ensure_dir(workspace / "tts")
    ensure_dir(workspace / "subtitles")
    ensure_dir(workspace / "cache")
    return workspace


def _write_asr_artifacts(
    workspace: Path,
    transcript: Transcript,
    lines: list[Line],
) -> dict[str, str]:
    asr_path = write_json(workspace / "asr.json", transcript.to_dict())
    lines_path = write_json(
        workspace / "lines.en.json", [line.to_dict() for line in lines]
    )
    srt_path = workspace / "lines.en.srt"
    srt_path.write_text(format_srt(lines, "en"), encoding="utf-8")
    ass_path = workspace / "lines.en.ass"
    ass_path.write_text(format_ass(lines, "en"), encoding="utf-8")
    return {
        "asr_json": str(asr_path),
        "lines_json": str(lines_path),
        "lines_srt": str(srt_path),
        "lines_ass": str(ass_path),
    }


def _run_phase1(
    input_path: str | Path,
    workspace: Path,
    config: dict[str, Any],
    *,
    force: bool,
    warnings: list[str],
    artifacts: dict[str, str],
    timings: dict[str, float],
) -> tuple[list[Line], Transcript, SeparationResult, DiarizationResult]:
    stage_start = time.monotonic()
    source_wav = workspace / "source.wav"
    if force or not source_wav.exists():
        extract_wav(
            input_path,
            source_wav,
            sample_rate=int(get(config, "source.sample_rate_hz", 48000)),
            channels=2,
        )
    timings["ingest_s"] = round(time.monotonic() - stage_start, 3)
    artifacts["source_wav"] = str(source_wav.resolve())

    stage_start = time.monotonic()
    separation = separate_dialogue(source_wav, workspace, config, force=force)
    warnings.extend(separation.warnings)
    artifacts["vocals_wav"] = str(separation.vocals.resolve())
    if separation.bg is not None:
        artifacts["bg_wav"] = str(separation.bg.resolve())
    timings["separate_s"] = round(time.monotonic() - stage_start, 3)

    stage_start = time.monotonic()
    asr_path = workspace / "asr.json"
    transcript = transcribe(
        separation.vocals,
        config,
        cache_path=None if force else asr_path,
    )
    diarization_input = separation.vocals

    if (
        separation.separated
        and get(config, "asr.compare_with_source", True)
        and get(config, "separation.compare_asr_wer", True)
    ):
        source_asr_path = workspace / "asr.source.json"
        source_transcript = transcribe(
            source_wav,
            config,
            cache_path=None if force else source_asr_path,
        )
        write_json(source_asr_path, source_transcript.to_dict())
        artifacts["asr_source_json"] = str(source_asr_path)
        wer = word_error_rate(source_transcript.text, transcript.text)
        threshold = float(get(config, "separation.wer_fallback_threshold", 0.35))
        if wer > threshold:
            warnings.append(
                f"Separation changed ASR text (WER={wer:.3f} > {threshold}); "
                "using the unseparated transcript and audio."
            )
            transcript = source_transcript
            diarization_input = source_wav
    timings["asr_s"] = round(time.monotonic() - stage_start, 3)

    stage_start = time.monotonic()
    diarization_path = workspace / "diarization.json"
    diarization = assign_speakers(
        diarization_input,
        transcript.words,
        config,
        cache_path=None if force else diarization_path,
    )
    warnings.extend(diarization.warnings)
    write_json(diarization_path, diarization.to_dict())
    artifacts["diarization_json"] = str(diarization_path)
    timings["diarize_s"] = round(time.monotonic() - stage_start, 3)

    lines = merge_words(diarization.words, config)
    artifacts.update(_write_asr_artifacts(workspace, transcript, lines))
    return lines, transcript, separation, diarization


def _run_translation(
    workspace: Path,
    lines: list[Line],
    config: dict[str, Any],
    *,
    force: bool,
    warnings: list[str],
    artifacts: dict[str, str],
    timings: dict[str, float],
) -> None:
    stage_start = time.monotonic()
    hinglish_json = workspace / "lines.hinglish.json"
    needs_translate = force or not hinglish_json.exists()
    if not needs_translate:
        translation = load_translation_cache(hinglish_json, lines)
        # A previous run may have cached empty/failed translations; redo so TTS
        # gets Hindi text instead of silently falling back to English.
        if lines and not any(line.text_hi_dev for line in lines):
            warnings.append("Cached translation has no Hindi text; re-running translation.")
            needs_translate = True
        else:
            warnings.extend(translation.warnings)

    if needs_translate:
        translation = translate_lines(lines, config)
        warnings.extend(translation.warnings)
        write_json(hinglish_json, translation.to_dict())

    srt_path = workspace / "lines.hinglish.srt"
    style = str(get(config, "output.style", "devanagari"))
    srt_path.write_text(format_srt(lines, style), encoding="utf-8")
    ass_path = workspace / "lines.hinglish.ass"
    ass_path.write_text(format_ass(lines, style), encoding="utf-8")
    artifacts.update(
        {
            "hinglish_json": str(hinglish_json),
            "hinglish_srt": str(srt_path),
            "hinglish_ass": str(ass_path),
        }
    )
    timings["translate_s"] = round(time.monotonic() - stage_start, 3)


def _run_dub(
    workspace: Path,
    lines: list[Line],
    config: dict[str, Any],
    *,
    force: bool,
    warnings: list[str],
    artifacts: dict[str, str],
    timings: dict[str, float],
) -> tuple[Path | None, bool]:
    stage_start = time.monotonic()
    tts_json = workspace / "tts" / "tts_result.json"
    tts_changed = force or not tts_json.exists()
    if tts_changed:
        tts_result = synthesize_lines(lines, workspace, config)
        write_json(tts_json, tts_result.to_dict())
    else:
        tts_result = load_tts_cache(tts_json, lines, config)
        # Old caches may contain audio rendered from transliterated Roman text.
        # The hash-checked filenames reject those, so re-render what is missing.
        if any(
            line.id not in tts_result.paths
            for line in lines
            if spoken_text(line).strip()
        ):
            tts_result = synthesize_lines(lines, workspace, config)
            write_json(tts_json, tts_result.to_dict())
            tts_changed = True
    warnings.extend(tts_result.warnings)

    timing_json = workspace / "timing_result.json"
    timing_changed = tts_changed or force or not timing_json.exists()
    if timing_changed:
        timing_result = fit_to_slots(lines, workspace, config, tts_result)
        write_json(timing_json, timing_result.to_dict())
    else:
        timing_result = load_timing_cache(timing_json, lines)
    warnings.extend(timing_result.warnings)

    artifacts["tts_result"] = str(tts_json)
    artifacts["timing_result"] = str(timing_json)
    timings["tts_timing_s"] = round(time.monotonic() - stage_start, 3)

    changed = tts_changed or timing_changed
    if timing_result.dub_wav is not None and timing_result.dub_wav.exists():
        artifacts["dub_wav"] = str(timing_result.dub_wav.resolve())
        return timing_result.dub_wav, changed
    warnings.append("No dub track was produced; final mixing is skipped.")
    return None, changed


def run_pipeline(
    input_path: str | Path,
    episode_id: str,
    config: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Run the configured phases of the dubbing pipeline."""
    started = time.monotonic()
    workspace = create_episode_workspace(episode_id, config)
    warnings: list[str] = []
    artifacts: dict[str, str] = {}
    timings: dict[str, float] = {}
    phases = requested_phases(config)
    completed = list(PHASE1_COMPLETED)

    lines, transcript, separation, diarization = _run_phase1(
        input_path,
        workspace,
        config,
        force=force,
        warnings=warnings,
        artifacts=artifacts,
        timings=timings,
    )

    if 2 in phases:
        _run_translation(
            workspace,
            lines,
            config,
            force=force,
            warnings=warnings,
            artifacts=artifacts,
            timings=timings,
        )
        completed.extend(("translate", "hinglish"))
    elif 3 in phases:
        # TTS needs translated Hindi text; load it if phase 2 was not requested.
        hinglish_json = workspace / "lines.hinglish.json"
        if hinglish_json.exists():
            translation = load_translation_cache(hinglish_json, lines)
            warnings.extend(translation.warnings)
            artifacts.setdefault("hinglish_json", str(hinglish_json))
        else:
            warnings.append(
                "Phase 3 needs translated Hindi text; include phase 2 (e.g. --phases 1,2,3,4)."
            )

    dub_wav: Path | None = None
    dub_changed = False
    if 3 in phases:
        if not any((line.text_hi_dev or "").strip() for line in lines):
            warnings.append(
                "Phase 3 needs Hindi translation (text_hi_dev). Re-run with phases including 2."
            )
        if not any(spoken_text(line).strip() for line in lines):
            warnings.append(
                "Phase 3 needs translated text to speak; no translated text found in lines."
            )
        else:
            dub_wav, dub_changed = _run_dub(
                workspace,
                lines,
                config,
                force=force,
                warnings=warnings,
                artifacts=artifacts,
                timings=timings,
            )
            if dub_wav is not None:
                completed.extend(("tts", "timing"))
            else:
                warnings.append("Phase 3 produced no dub audio; check TTS deps/model access (HF_TOKEN).")

    if 4 in phases:
        if dub_wav is None:
            # Allow reruns where phase 3 audio already exists on disk.
            existing_dub = workspace / "dub_only.wav"
            if existing_dub.exists():
                dub_wav = existing_dub
                artifacts.setdefault("dub_wav", str(dub_wav.resolve()))
        if dub_wav is None:
            warnings.append("Phase 4 needs a dub track; run with phases [1,2,3,4].")
        else:
            stage_start = time.monotonic()
            final_path = workspace / "final.mp4"
            source_wav_path = workspace / "source.wav"
            bg_for_mix = separation.bg
            if bg_for_mix is None:
                # Do NOT fall back to source.wav as BGM bed: it contains original
                # dialogue and would bleed the source voice under the dub.
                warnings.append(
                    "No separated BGM stem; mixing dub without background bed."
                )

            if force or dub_changed or not final_path.exists():
                mix_result = mix_and_mux(
                    input_path,
                    dub_wav,
                    bg_for_mix,
                    final_path,
                    config,
                )
                warnings.extend(mix_result.warnings)
            artifacts["final"] = str(final_path.resolve())
            timings["mix_s"] = round(time.monotonic() - stage_start, 3)
            completed.append("mix")

    voice_map = get(config, "tts.speaker_voice_map", {}) or {}
    speakers = sorted({line.speaker for line in lines})
    manifest = EpisodeManifest(
        episode_id=episode_id,
        input_path=str(Path(input_path).resolve()),
        workspace=str(workspace.resolve()),
        lines=lines,
        speakers={
            speaker: str(voice_map.get(speaker, "")) for speaker in speakers
        },
        warnings=warnings,
    )
    manifest_path = write_json(workspace / "manifest.json", manifest.to_dict())
    artifacts["manifest"] = str(manifest_path)

    qc_report = {
        "phase": "+".join(f"phase{value}" for value in phases),
        "generated_at_unix": round(time.time(), 3),
        "episode_id": episode_id,
        "duration_s": round(transcript.duration, 3),
        "language": transcript.language,
        "asr_model": transcript.model,
        "diarization_backend": diarization.backend,
        "separation": separation.to_dict(),
        "word_count": sum(line.meta.get("word_count", 0) for line in lines),
        "line_count": len(lines),
        "speakers": speakers,
        "timings_s": timings,
        "total_runtime_s": round(time.monotonic() - started, 3),
        "warnings": warnings,
        "artifacts": artifacts,
    }
    qc_path = workspace / "qc_report.json"
    artifacts["qc_report"] = str(qc_path.resolve())
    write_json(qc_path, qc_report)

    return {
        "episode_id": episode_id,
        "workspace": str(workspace.resolve()),
        "source_wav": str((workspace / "source.wav").resolve()),
        "manifest": str(manifest_path),
        "qc_report": str(qc_path),
        "artifacts": artifacts,
        "completed": completed,
        "pending": [name for name, _ in STAGES if name not in completed],
        "warnings": warnings,
    }
