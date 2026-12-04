# AniDub — CPU-first English Dub → Hindi (Devanagari) Dub

Revised plan for this laptop: **no GPU available**, NPU not directly usable from WSL/Linux, CPU-only inference, Hindi Devanagari output (Roman Hinglish optional), **no voice cloning**, preset voices only, first target **4–5 minute clips**.

## Decisions locked in

| Decision | Choice |
|---|---|
| Runtime | WSL Ubuntu, Linux Python 3.11 via `uv` |
| Package manager | `uv` (WSL binary), never Windows `uv.exe` for this repo |
| Compute | CPU-only; ONNX/INT8 and small models preferred |
| NPU | Not used in v1. Windows NPU drivers are not exposed to WSL inference stack; revisit later via Windows-side ONNX runner if needed |
| Output language | Hindi in Devanagari, e.g. `तुम क्या कर रहे हो?`; Roman Hinglish optional |
| Voices | Fixed preset voices from an “arsenal”; one stable voice per detected speaker; no cloning |
| First target | 4–5 minute clips |
| Scale-up | Only after 4–5 minute pipeline passes quality checks |
| Project location | Everything stays in `C:\Dev\Projects\Anidub` (same folder from WSL as `/mnt/c/Dev/Projects/Anidub`) |

## CPU-first model stack

| Stage | v1 choice | Why / caveat |
|---|---|---|
| Ingest | `ffmpeg` / `ffprobe` | Extract WAV, mux final video. Needs Ubuntu packages. |
| BGM/SFX removal | Demucs v4 `htdemucs` (CPU) | Best separation quality in v1. Slower than ONNX on CPU; ONNX MDX-Net `Voc_FT` via `audio-separator` remains the fallback. |
| Cleansing | Optional `MossFormer2_SE_16K` / `FRCRN_SE_16K` ONNX | Only if artifacts are acceptable; compare ASR before/after. |
| ASR | `faster-whisper` with `small.en` CTranslate2 INT8 | `base.en` for drafts, `small.en` default, `medium.en` only if time allows. Force English. |
| Alignment | WhisperX word alignment or `faster-whisper` word timestamps | Word timings are mandatory. |
| Diarization | `pyannote/speaker-diarization-community-1` exclusive output + utterance-embedding refinement with `num_speakers` hint | Best open-source pyannote pipeline; exclusive (non-overlapping) turns plus a global utterance-embedding pass give far more reliable word-to-speaker assignment. CPU-slow but works for 4–5 min. |
| Line merging | Local Python rule engine, no model | Punctuation + pauses + max words/chars. |
| Translation | `indictrans2-en-indic-dist-200M` ONNX (or PyTorch if ONNX unavailable) | English → Hindi Devanagari on CPU; batch lines. Devanagari is also the TTS input. |
| Hinglish (optional) | `IndicXlit` or pure `indic-transliteration` + loanword glossary | Devanagari → Roman Hindi for subtitle-only workflows. Disabled by default so the voice model gets Devanagari directly. |
| TTS | Kokoro-82M preset Hindi voices | `hf_alpha`, `hf_beta`, `hm_omega`, `hm_psi`. Apache-2.0. CPU-slow but workable. No cloning. |
| Timing | `rubberband` CLI or ffmpeg `atempo` | Pitch-preserving stretch within 0.82×–1.22×. |
| Mixing | `ffmpeg` + `pyloudnorm` | Duck/remove BGM bed, loudnorm, mux with `-c:v copy`. |
| Review | Gradio reviewer | Correct speaker names, translations, and line timings. |

## Pipeline stages

```text
input.mp4
  1. probe + extract 48 kHz WAV
  2. separate dialogue / BGM bed (Demucs v4, ONNX MDX-Net fallback)
  3. ASR with word timestamps (faster-whisper small.en int8)
  4. diarize (pyannote community-1, num_speakers hint) → SPEAKER_00...
  5. merge words into subtitle lines
  6. translate English → Hindi Devanagari (IndicTrans2 200M ONNX)
  7. optional romanize + code-mix → Roman Hinglish subtitles
  8. synthesize each line from Devanagari with preset Kokoro voice mapped per speaker
  9. stretch/pad to original slot
 10. mix dub + optional ducked BGM bed
 11. mux final video + SRT/ASS/JSON + QC report
```

## Speaker-to-voice policy

- Diarization output remains anonymous: `SPEAKER_00`, `SPEAKER_01`, ...
- The reviewer assigns a preset voice to each speaker.
- Default arsenal:
  - `hf_alpha` — female
  - `hf_beta` — female
  - `hm_omega` — male
  - `hm_psi` — male
- Same speaker ID always maps to the same voice for the whole episode.
- No reference audio, no cloning, no IndicF5 in v1.

## Why not use the NPU yet

- WSL does not expose the Windows NPU driver stack to Linux PyTorch/ONNX Runtime reliably.
- `onnxruntime` has Windows DirectML, but running it from WSL against a Windows NPU is not a clean v1 path.
- CPU INT8 ONNX is predictable and portable.
- Later, if needed: run the separation/ASR stage on Windows-side Python with DirectML/NPU and hand WAV/JSON outputs back to this WSL project.

## Runtime expectations on CPU

For a 4–5 minute clip:

| Stage | Rough cost |
|---|---|
| Separation (Demucs v4 CPU) | several minutes |
| ASR `small.en` int8 | minutes |
| Diarization | minutes |
| Translation 200M ONNX | under a minute to a few minutes |
| Kokoro TTS line-by-line | minutes |
| Mix/mux | seconds |

A full clip may take **20–60+ minutes** depending on CPU. That is acceptable for v1; correctness and reviewability matter more than speed.

## Phased delivery

### Phase 0 — Scaffold and environment (this step)

- Local `PLAN.md`, `README.md`, `pyproject.toml`, `uv.lock`.
- CPU-friendly dependency groups; heavy models are optional extras.
- CLI: `check-env`, `probe`, `init-episode`, `plan`, `requests`.
- Pure-Python line merging and subtitle writers with tests.

Acceptance:

```bash
uv run anidub check-env
uv run anidub init-episode sample-01
uv run pytest
```

### Phase 1 — Audio + transcript + speakers (implemented)

- `separate.py`: Demucs v4 `htdemucs` by default, with ONNX MDX-Net Voc_FT via `audio-separator` as fallback; writes `vocals.wav` / `bg.wav` and records the backend/model used.
- `asr.py`: `faster-whisper small.en` int8 on CPU with word timestamps; writes `asr.json`.
- `diarize.py`: pyannote community-1 with `num_speakers`; falls back to `manual_turns` / `UNKNOWN` without `HF_TOKEN`; writes `diarization.json`.
- `merge_lines.py`: groups words into `lines.en.json`, `lines.en.srt`, `lines.en.ass`.
- `orchestrator.py`: runs all stages, caches artifacts, compares separated vs source ASR with WER, writes `manifest.json` and `qc_report.json`.
- CLI: `uv run anidub run INPUT --episode ID [--force]` and `uv run anidub prefetch-models`.

Acceptance: 60-second test clip yields monotonic word timings and speaker labels.

### Phase 2 — Translation + Hindi subtitles (implemented)

- IndicTrans2 200M English → Hindi Devanagari via `transformers`.
- Devanagari is the default text for subtitles, the reviewer, and TTS.
- Optional ITRANS → readable Roman, code-mix replacements, and per-show glossary via `output.write_roman: true`.
- Write `lines.hinglish.json`, `lines.hinglish.srt`, `lines.hinglish.ass`.

Acceptance: 20 sampled lines are understandable Hindi and keep original timings.

### Phase 3 — Kokoro voices + timing (implemented)

- Fixed Kokoro voice per diarized speaker; no cloning.
- TTS consumes Devanagari directly; transliteration is not needed and can make the Hindi G2P mispronounce words.
- Synthesize per line into `tts/line_*.wav`.
- Rubberband on Linux, FFmpeg `atempo` on Windows, clamped speed bounds.
- Assemble absolute-timeline `dub_only.wav` with drift per line.

Acceptance: no cumulative drift over a 5-minute clip; each line stays within ±150 ms of its slot where possible.

### Phase 4 — Mixing + reviewer UI (implemented)

- BGM duck/remove modes and loudness normalization.
- Final MP4 mux with `-c:v copy`.
- Gradio reviewer for editing transcript, speaker map, and timing.

Acceptance: watchable `final.mp4` plus editable SRT/ASS/JSON.

Enable phases with `pipeline.phases` in `configs/default.yaml` or `--phases 1,2,3,4`.

### Phase 5 — Scale-up (batch implemented)

- `anidub batch <dir>` runs the pipeline over every media file and writes a summary.
- Stronger ASR model if quality demands.
- More voices and per-show glossaries.
- Optional Windows-side NPU runner (not planned for v1).

## Risk controls specific to CPU

- Always run stages separately and cache outputs; never redo separation just to fix a translation.
- Use `base.en` first for a fast draft, then `small.en` for the real pass.
- Compare ASR WER before/after separation; skip aggressive cleanup if it hurts.
- Keep pyannote optional until a clip proves diarization is needed.
- Cap TTS line length so Kokoro does not rush or collapse.
- If a line cannot fit its slot, shorten the Hinglish text before stretching aggressively.

## Legal / ethical guardrails

- Only process clips you have rights to work with.
- Preset voices only; no cloning of anime characters or actors.
- Keep model licenses documented in `docs/licenses.md`.
- Do not redistribute source clips or generated character-voice clones.
