"""Local Gradio studio for step-by-step dubbing.

Provides buttons to run each stage, inspect/edit outputs, adjust TTS prompt,
generate speech, and build the final mix.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

from anidub.config import get, load_config
from anidub.models import Line, Transcript, Word
from anidub.pipeline.asr import transcribe
from anidub.pipeline.diarize import assign_speakers
from anidub.pipeline.ingest import extract_wav
from anidub.pipeline.merge_lines import merge_words
from anidub.pipeline.mix import mix_and_mux
from anidub.pipeline.separate import separate_dialogue
from anidub.pipeline.subtitles import format_ass, format_srt
from anidub.pipeline.timing import fit_to_slots, load_timing_cache
from anidub.pipeline.translate import load_translation_cache, translate_lines
from anidub.pipeline.tts import load_tts_cache, spoken_text, synthesize_lines
from anidub.utils.cache import ensure_dir, read_json, write_json

LINE_HEADERS = ["id", "start", "end", "speaker", "text_en", "text_hi_dev", "text_hi_roman"]


def _workspace(episode_id: str, config: dict[str, Any]) -> Path:
    base = Path(get(config, "project.work_dir", "work/episodes"))
    ws = ensure_dir(base / episode_id)
    ensure_dir(ws / "tts")
    ensure_dir(ws / "subtitles")
    ensure_dir(ws / "cache")
    return ws


def _load_lines(ws: Path) -> list[Line]:
    # Prefer edited manifest, then hinglish, then english lines.
    manifest = ws / "manifest.json"
    if manifest.exists():
        data = read_json(manifest)
        items = data.get("lines") or []
        if items:
            return [Line.from_dict(item) for item in items]
    hinglish = ws / "lines.hinglish.json"
    if hinglish.exists():
        data = read_json(hinglish)
        items = data.get("lines") or []
        if items:
            return [Line.from_dict(item) for item in items]
    en = ws / "lines.en.json"
    if en.exists():
        return [Line.from_dict(item) for item in read_json(en)]
    return []


def _save_lines(ws: Path, lines: list[Line], config: dict[str, Any]) -> Path:
    manifest_path = ws / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    manifest.update({
        "episode_id": manifest.get("episode_id") or ws.name,
        "workspace": str(ws.resolve()),
        "lines": [line.to_dict() for line in lines],
        "speakers": manifest.get("speakers") or (get(config, "tts.speaker_voice_map", {}) or {}),
    })
    write_json(manifest_path, manifest)
    # also keep hinglish/json outputs in sync
    write_json(ws / "lines.hinglish.json", {"backend": "studio", "warnings": [], "lines": [l.to_dict() for l in lines]})
    (ws / "lines.hinglish.srt").write_text(format_srt(lines, str(get(config, "output.style", "devanagari"))), encoding="utf-8")
    (ws / "lines.hinglish.ass").write_text(format_ass(lines, str(get(config, "output.style", "devanagari"))), encoding="utf-8")
    (ws / "lines.en.srt").write_text(format_srt(lines, "en"), encoding="utf-8")
    return manifest_path


def _rows(lines: list[Line]) -> list[list[Any]]:
    return [[getattr(line, h, "") for h in LINE_HEADERS] for line in lines]


def _rows_to_lines(rows: Any, existing: list[Line]) -> list[Line]:
    by_id = {l.id: l for l in existing}
    out: list[Line] = []
    for row in rows or []:
        rec = dict(zip(LINE_HEADERS, row))
        line_id = int(rec.get("id") or 0)
        base = by_id.get(line_id)
        line = base or Line(id=line_id, start=0.0, end=0.0, speaker="UNKNOWN", text_en="")
        line.id = line_id
        line.start = float(rec.get("start") or 0.0)
        line.end = float(rec.get("end") or 0.0)
        line.speaker = str(rec.get("speaker") or "UNKNOWN")
        line.text_en = str(rec.get("text_en") or "")
        line.text_hi_dev = str(rec.get("text_hi_dev") or "") or None
        line.text_hi_roman = str(rec.get("text_hi_roman") or "") or None
        out.append(line)
    return out


def _log(msg: str, log: str) -> str:
    return (log + "\n" if log else "") + msg


def _read_text(path: Path, limit: int = 20000) -> str:
    if not path.exists():
        return f"(missing) {path.name}"
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) > limit:
        return text[:limit] + f"\n... ({len(text)} chars total)"
    return text


def launch_studio(
    episode_id: str,
    config_path: str | Path,
    *,
    input_path: str | None = None,
    host: str | None = None,
    port: int | None = None,
) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("gradio is not installed; run 'uv sync --extra ui'.") from exc

    base_config = load_config(config_path)
    ws = _workspace(episode_id, base_config)
    state = {"config_path": str(config_path), "input_path": input_path or "", "episode_id": episode_id}

    def _cfg(voice, expressivity, pace, pitch, environment, sample_rate, speed):
        cfg = load_config(state["config_path"])
        cfg.setdefault("tts", {})
        cfg["tts"]["voice"] = voice
        cfg["tts"]["speaker_voice_map"] = {k: voice for k in (get(cfg, "tts.speaker_voice_map", {}) or {}).keys()} or {
            "SPEAKER_00": voice, "SPEAKER_01": voice, "SPEAKER_02": voice, "SPEAKER_03": voice
        }
        cfg["tts"]["expressivity"] = expressivity
        cfg["tts"]["pace"] = pace
        cfg["tts"]["pitch"] = pitch
        cfg["tts"]["environment"] = environment
        cfg["tts"]["sample_rate_hz"] = int(sample_rate)
        cfg["tts"]["speed"] = float(speed)
        cfg["tts"]["device"] = str(get(cfg, "tts.device", "NPU"))
        # persist studio tts choices
        write_json(ws / "studio_tts.json", cfg["tts"])
        return cfg

    def _load_tts_defaults():
        cfg = load_config(state["config_path"])
        saved = ws / "studio_tts.json"
        if saved.exists():
            cfg.setdefault("tts", {}).update(read_json(saved))
        t = cfg.get("tts", {})
        return (
            t.get("voice", "Divya"),
            t.get("expressivity", "very expressive and animated"),
            t.get("pace", "moderate"),
            t.get("pitch", "slightly high"),
            t.get("environment", "close-sounding with minimal background noise"),
            int(t.get("sample_rate_hz", 44100)),
            float(t.get("speed", 1.0)),
        )

    def refresh():
        lines = _load_lines(ws)
        final = ws / "final.mp4"
        dub = ws / "dub_only.wav"
        source = ws / "source.wav"
        return (
            _rows(lines),
            _read_text(ws / "lines.en.srt"),
            _read_text(ws / "lines.hinglish.srt"),
            _read_text(ws / "qc_report.json") if (ws / "qc_report.json").exists() else "(no qc_report.json yet)",
            str(final) if final.exists() else None,
            str(dub) if dub.exists() else None,
            str(source) if source.exists() else None,
            f"Workspace: {ws}\nLines: {len(lines)}\nFinal exists: {final.exists()}\nDub exists: {dub.exists()}",
        )

    def save_lines(rows, log):
        try:
            existing = _load_lines(ws)
            lines = _rows_to_lines(rows, existing)
            if not lines:
                return _log("No lines to save.", log), *refresh()
            _save_lines(ws, lines, load_config(state["config_path"]))
            return _log(f"Saved {len(lines)} lines to manifest/hinglish outputs.", log), *refresh()
        except Exception:
            return _log(traceback.format_exc(), log), *refresh()

    def run_ingest(input_file, log):
        try:
            inp = input_file or state["input_path"]
            if not inp:
                return _log("Provide an input video/audio path.", log), *refresh()
            state["input_path"] = inp
            cfg = load_config(state["config_path"])
            out = ws / "source.wav"
            extract_wav(inp, out, sample_rate=int(get(cfg, "source.sample_rate_hz", 48000)), channels=2)
            return _log(f"Ingest OK: {out}", log), *refresh()
        except Exception:
            return _log(traceback.format_exc(), log), *refresh()

    def run_separate(log):
        try:
            cfg = load_config(state["config_path"])
            res = separate_dialogue(ws / "source.wav", ws, cfg, force=True)
            msg = f"Separate OK: vocals={res.vocals.name} bg={(res.bg.name if res.bg else None)} model={res.model}"
            for w in res.warnings: msg += f"\nWARN: {w}"
            return _log(msg, log), *refresh()
        except Exception:
            return _log(traceback.format_exc(), log), *refresh()

    def run_asr(log):
        try:
            cfg = load_config(state["config_path"])
            vocal = ws / "vocals.wav" if (ws / "vocals.wav").exists() else ws / "source.wav"
            tr = transcribe(vocal, cfg, cache_path=ws / "asr.json")
            lines = merge_words([Word.from_dict(w.to_dict()) for w in tr.words], cfg)
            write_json(ws / "lines.en.json", [l.to_dict() for l in lines])
            (ws / "lines.en.srt").write_text(format_srt(lines, "en"), encoding="utf-8")
            (ws / "lines.en.ass").write_text(format_ass(lines, "en"), encoding="utf-8")
            _save_lines(ws, lines, cfg)
            return _log(f"ASR OK: {len(tr.words)} words, {len(lines)} lines. transcript={tr.text[:120]}", log), *refresh()
        except Exception:
            return _log(traceback.format_exc(), log), *refresh()

    def run_diarize(log):
        try:
            cfg = load_config(state["config_path"])
            asr = ws / "asr.json"
            if not asr.exists():
                return _log("Run ASR first (missing asr.json).", log), *refresh()
            data = read_json(asr)
            words = [Word.from_dict(w) for w in data.get("words", [])]
            audio = ws / "vocals.wav" if (ws / "vocals.wav").exists() else ws / "source.wav"
            diar = assign_speakers(audio, words, cfg, cache_path=ws / "diarization.json")
            lines = merge_words(diar.words, cfg)
            write_json(ws / "lines.en.json", [l.to_dict() for l in lines])
            (ws / "lines.en.srt").write_text(format_srt(lines, "en"), encoding="utf-8")
            _save_lines(ws, lines, cfg)
            msg = f"Diarize OK: speakers={diar.speakers} lines={len(lines)} backend={diar.backend}"
            for w in diar.warnings: msg += f"\nWARN: {w}"
            return _log(msg, log), *refresh()
        except Exception:
            return _log(traceback.format_exc(), log), *refresh()

    def run_translate(log, rows):
        try:
            cfg = load_config(state["config_path"])
            lines = _rows_to_lines(rows, _load_lines(ws))
            if not lines:
                return _log("No lines to translate. Run ASR first.", log), *refresh()
            res = translate_lines(lines, cfg)
            _save_lines(ws, lines, cfg)
            msg = f"Translate OK: backend={res.backend} lines={len(lines)}"
            for w in res.warnings: msg += f"\nWARN: {w}"
            return _log(msg, log), *refresh()
        except Exception:
            return _log(traceback.format_exc(), log), *refresh()

    def run_tts(log, rows, voice, expressivity, pace, pitch, environment, sample_rate, speed):
        try:
            cfg = _cfg(voice, expressivity, pace, pitch, environment, sample_rate, speed)
            lines = _rows_to_lines(rows, _load_lines(ws))
            if not lines:
                return _log("No lines. Run ASR/translate first.", log), *refresh()
            if not any((l.text_hi_dev or "").strip() for l in lines):
                return _log("No Hindi translation found (text_hi_dev). Run Translate first.", log), *refresh()
            tts_res = synthesize_lines(lines, ws, cfg)
            write_json(ws / "tts" / "tts_result.json", tts_res.to_dict())
            timing = fit_to_slots(lines, ws, cfg, tts_res)
            write_json(ws / "timing_result.json", timing.to_dict())
            _save_lines(ws, lines, cfg)
            preview = ws / "tts"
            wavs = sorted(preview.glob('*.wav'))[-5:]
            msg = f"TTS OK: audio_files={len(tts_res.paths)} dub={(str(timing.dub_wav) if timing.dub_wav else None)}"
            if wavs:
                msg += "\nRecent WAVs: " + ", ".join(p.name for p in wavs)
            for w in (tts_res.warnings + timing.warnings): msg += f"\nWARN: {w}"
            return _log(msg, log), *refresh()
        except Exception:
            return _log(traceback.format_exc(), log), *refresh()

    def run_mix(log, rows, input_file):
        try:
            cfg = load_config(state["config_path"])
            lines = _rows_to_lines(rows, _load_lines(ws))
            inp = input_file or state.get("input_path") or ""
            if inp:
                state["input_path"] = inp
            if not inp:
                return _log("Set input video/audio path and click Ingest (or provide --input).", log), *refresh()
            dub = ws / "dub_only.wav"
            if not dub.exists():
                return _log("Missing dub_only.wav. Run Generate Speech first.", log), *refresh()
            bg = ws / "bg.wav" if (ws / "bg.wav").exists() else None
            final = ws / "final.mp4"
            mix = mix_and_mux(inp, dub, bg, final, cfg)
            msg = f"Mix OK: {mix.output}"
            for w in mix.warnings: msg += f"\nWARN: {w}"
            # write qc report
            write_json(ws / "qc_report.json", {"episode_id": ws.name, "artifacts": {"final": str(final.resolve()), "dub": str(dub.resolve())}, "warnings": mix.warnings})
            if lines:
                _save_lines(ws, lines, cfg)
            return _log(msg, log), *refresh()
        except Exception:
            return _log(traceback.format_exc(), log), *refresh()

    def load_outputs():
        lines = _load_lines(ws)
        return _rows(lines), _read_text(ws / "lines.en.srt"), _read_text(ws / "lines.hinglish.srt")

    vdef = _load_tts_defaults()
    with gr.Blocks(title=f"AniDub Studio - {episode_id}") as demo:
        gr.Markdown(f"# AniDub Studio\nEpisode: `{episode_id}`  \nWorkspace: `{ws}`")
        with gr.Row():
            input_box = gr.Textbox(value=state["input_path"], label="Input video/audio path (for ingest/mix)", scale=4)
            refresh_btn = gr.Button("Refresh", scale=1)
        status_box = gr.Textbox(label="Status", lines=4, interactive=False)
        with gr.Row():
            ingest_btn = gr.Button("1. Ingest")
            sep_btn = gr.Button("2. Separate")
            asr_btn = gr.Button("3. ASR")
            diar_btn = gr.Button("4. Diarize")
            tr_btn = gr.Button("5. Translate")
            tts_btn = gr.Button("6. Generate Speech", variant="primary")
            mix_btn = gr.Button("7. Combine/Mix", variant="primary")
        with gr.Row():
            save_btn = gr.Button("Save line edits")
        with gr.Tabs():
            with gr.Tab("Lines / Edit"):
                lines_table = gr.Dataframe(value=_rows(_load_lines(ws)), headers=LINE_HEADERS, interactive=True, wrap=True, label="Dialogue lines (edit text_hi_dev to change dubbed speech)")
            with gr.Tab("Subtitles / Outputs"):
                en_srt = gr.Textbox(label="English SRT", lines=16)
                hi_srt = gr.Textbox(label="Hindi SRT", lines=16)
            with gr.Tab("TTS Voice / Expressiveness"):
                voice = gr.Textbox(value=vdef[0], label="Voice name (e.g. Divya)")
                expressivity = gr.Textbox(value=vdef[1], label="Expressivity")
                pace = gr.Textbox(value=vdef[2], label="Pace")
                pitch = gr.Textbox(value=vdef[3], label="Pitch")
                environment = gr.Textbox(value=vdef[4], label="Environment/recording quality")
                sample_rate = gr.Number(value=vdef[5], label="TTS sample rate", precision=0)
                speed = gr.Number(value=vdef[6], label="Speed")
                gr.Markdown("Tip: edit lines' `text_hi_dev` in the Lines tab, then click **Generate Speech**. Use **Combine/Mix** to rebuild final video.")
            with gr.Tab("Preview"):
                final_video = gr.Video(label="Final video (if exists)")
                dub_audio = gr.Audio(label="Dub-only audio", type="filepath")
                src_audio = gr.Audio(label="Source WAV", type="filepath")
                qc_box = gr.Textbox(label="QC report / info", lines=12)

        log = gr.Textbox(label="Step log", lines=14)

        outputs = [lines_table, en_srt, hi_srt, qc_box, final_video, dub_audio, src_audio, status_box]
        refresh_btn.click(refresh, outputs=outputs)
        save_btn.click(save_lines, inputs=[lines_table, log], outputs=[log, *outputs])
        ingest_btn.click(run_ingest, inputs=[input_box, log], outputs=[log, *outputs])
        sep_btn.click(run_separate, inputs=[log], outputs=[log, *outputs])
        asr_btn.click(run_asr, inputs=[log], outputs=[log, *outputs])
        diar_btn.click(run_diarize, inputs=[log], outputs=[log, *outputs])
        tr_btn.click(run_translate, inputs=[log, lines_table], outputs=[log, *outputs])
        tts_btn.click(run_tts, inputs=[log, lines_table, voice, expressivity, pace, pitch, environment, sample_rate, speed], outputs=[log, *outputs])
        mix_btn.click(run_mix, inputs=[log, lines_table, input_box], outputs=[log, *outputs])

        # keep state input path in sync
        input_box.change(lambda v: state.__setitem__("input_path", v) or v, inputs=[input_box], outputs=[])
        demo.load(refresh, outputs=outputs)

    demo.launch(
        server_name=host or str(get(base_config, "review.host", "127.0.0.1")),
        server_port=port or int(get(base_config, "review.port", 7860)),
    )
