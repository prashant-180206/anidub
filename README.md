# AniDub

CPU-first pipeline that turns English-dubbed anime clips into **Hindi (Devanagari)** dubbed clips with timestamps, speaker labels, SRT/ASS subtitles, and preset voices. Roman Hinglish output remains available as an opt-in for subtitle-only workflows.

See [PLAN.md](PLAN.md) for the plan and [docs/requests.md](docs/requests.md) for request examples.

## Platform support

The project is now **Windows-first** and also works from WSL. Use the same `uv` environment everywhere: the `.venv` in this folder is created by **Windows `uv`**, so do not run it with Linux Python.

| Shell | uv to use | Notes |
|---|---|---|
| PowerShell / CMD | `uv` on PATH (scoop) | Recommended |
| WSL | `/mnt/c/Users/"Prashant Suthar"/scoop/shims/uv.exe` | Uses Windows Python and Windows wheels |

If you call `uv.exe` from WSL, run it with the project directory as the working directory; Windows interop translates `/mnt/c/...` to `C:\...` automatically.

```powershell
uv --version          # Windows uv
uv python install 3.11
uv sync --extra dev --extra audio
uv run anidub check-env
```

The Windows venv lives in `.venv\Scripts`; the old WSL venv and Linux uv caches have been removed.

## Python setup

Python 3.11 is pinned (`>=3.11,<3.12`). Heavy model dependencies are optional extras so the base install stays small.

```powershell
uv sync --extra dev --extra audio
uv run pytest
uv run ruff check src tests
```

## Extras

```powershell
uv sync --extra asr            # faster-whisper (CPU int8 word timestamps)
uv sync --extra separate       # Demucs v4 primary + ONNX MDX-Net fallback
uv sync --extra diarize        # pyannote community-1 (needs HF_TOKEN)
uv sync --extra translate      # transformers + IndicTrans2 (Windows-safe)
uv sync --extra transliterate  # optional Roman Hinglish subtitles
uv sync --extra tts            # Indic Parler-TTS preset voice (transformers/torch)
uv sync --extra ui             # Gradio reviewer
uv sync --extra align          # optional WhisperX alignment (unused by default)
uv sync --extra separate-demucs # Demucs only (already included in `separate`)
uv sync --extra separate-onnx   # ONNX MDX-Net fallback only
```

Separation defaults to **Demucs v4** (`htdemucs`) for cleaner vocals. The older
ONNX MDX-Net `Voc_FT` backend is still available and is used automatically when
Demucs is missing or fails. Demucs is slower on CPU; set
`separation.demucs_shifts` to `2`–`4` for a small quality gain at extra runtime.

The final mix now sets the BGM level **relative to the dub**
(`mixing.bg_gain_db_ducked`, default `-12 dB`) instead of applying a blind
`-22 dB` to an already quiet separated stem. `bg_max_boost_db` prevents a
near-silent backing stem from being amplified into noise, and the muxed audio is
kept at 48 kHz rather than loudnorm's internal 192 kHz.

Two extras are opt-in because their C extensions need a full Windows SDK:

```powershell
uv sync --extra translate-toolkit        # IndicTransToolkit preprocessor
uv sync --extra transliterate-ai4bharat   # IndicXlit romanizer (pulls fairseq)
```

The default translation path uses the tokenizer bundled with IndicTrans2. It keeps
the Hindi text in **Devanagari**, which the Indic Parler-TTS Hindi voice model pronounces well
most accurately, so `indic-transliteration` is only needed when you opt into
Roman subtitles with `output.write_roman: true`.

Install everything with `uv sync --all-extras` (Linux only), or the full Phase 1–4 stack on Windows:

```powershell
uv sync --extra dev --extra audio --extra asr --extra separate --extra diarize `
  --extra translate --extra tts
```

Add `--extra transliterate` only when you enable Roman Hinglish subtitles.

Phase 1 only:

```powershell
uv sync --extra dev --extra audio --extra asr --extra separate --extra diarize
```

`anidub batch` prints each episode's `final.mp4` (or workspace path when a phase
was skipped) and keeps the full artifact list in `batch_summary.json`.

## Hugging Face token

Diarization uses `pyannote/speaker-diarization-community-1` (the most accurate
open-source pyannote pipeline) and prefers its **exclusive** diarization output,
where each instant belongs to exactly one speaker. Short speaker flickers are
smoothed and nearby turns from the same speaker are merged before ASR words are
assigned, which keeps one voice per actual character. A second pass then
re-clusters whole utterance embeddings, because frame-level diarization
sometimes labels a long block as one speaker even when a short question/answer
exchange inside it clearly changes voice. Set `diarization.embedding_refine`
to `false` to use raw pyannote turns only. `num_speakers` (when known) is still
the strongest accuracy hint; otherwise the default range is 2–4 speakers.

The model is gated, so it needs a Hugging Face token with read access.

1. Copy `.env.example` to `.env` in the project root (`C:\Dev\Projects\Anidub\.env`).
2. Replace `hf_your_token_here` with your token from https://huggingface.co/settings/tokens.
3. Run `uv run anidub check-env` — it should show `HF_TOKEN: hf_...xxxx (from .env)`.

The token is loaded automatically by `python-dotenv` on import. Existing environment variables take precedence over `.env`. Without a token, diarization falls back to `UNKNOWN` speaker labels or `manual_turns`; the rest of the pipeline still works.

## Model download progress

First runs download model weights. Each stage prints a labelled line before loading, for example:

```text
↓ Loading Translation model (IndicTrans2): ai4bharat/indictrans2-en-indic-dist-200M (~1 GB)
  First run downloads weights; byte progress is shown below. Retries are automatic.
+ Translation model (IndicTrans2) ready in 42.3s
```

Byte-level tqdm progress bars are forced on even when output is redirected to a log. `hf-xet` is installed by default to speed up large Hugging Face downloads and make them resumable.

## System tools

- **FFmpeg**: `uv sync --extra audio` installs a bundled binary via `imageio-ffmpeg`. No system install needed.
- **ffprobe**: optional; `anidub probe` falls back to parsing `ffmpeg -i`.
- **rubberband**: optional; on Windows the pipeline uses FFmpeg `atempo` instead.
- **espeak-ng**: optional; not required for the Indic Parler-TTS backend.

## Quick start

```powershell
uv run anidub check-env
uv run anidub stages
uv run anidub probe tests/fixtures/jfk.flac
uv run anidub init-episode sample-01
uv run anidub plan
uv run anidub requests
```

A small public-domain sample is included at `tests/fixtures/jfk.flac`.

## Running phases

`configs/default.yaml` has `pipeline.phases: [1]`. Start with transcript quality, then enable later phases when it looks right.

```powershell
# Phase 1 only: separation + ASR + speakers + English lines
uv run anidub run tests/fixtures/jfk.flac --episode phase1-jfk

# Explicit phase selection
uv run anidub run tests/fixtures/jfk.flac --episode full-jfk --phases 1,2,3,4

# Force recompute instead of using cached artifacts
uv run anidub run tests/fixtures/jfk.flac --episode full-jfk --force

# Download models ahead of time
uv run anidub prefetch-models

# Process every clip in a directory
uv run anidub batch work/inputs --phases 1,2,3,4

# Edit lines, speakers, and timings
uv run anidub review --episode full-jfk
```

Phase outputs in `work/episodes/<id>/`:

```text
source.wav, vocals.wav, bg.wav
asr.json, asr.source.json, diarization.json
lines.en.json, lines.en.srt, lines.en.ass
lines.hinglish.json, lines.hinglish.srt, lines.hinglish.ass   (phase 2+, Devanagari by default)
tts/tts_result.json, tts/line_*.wav, tts/fitted_*.wav          (phase 3+)
timing_result.json, dub_only.wav                               (phase 3+)
final.mp4                                                      (phase 4+)
manifest.json, qc_report.json
```

Stages are cached, so changing translation does not repeat separation or ASR. `--force` recomputes everything.

## Translation and voice text

IndicTrans2 writes Hindi in **Devanagari** and that is the text sent to the TTS model.
Indic Parler-TTS handles Hindi Devanagari well; the Roman Hinglish path is
first loses distinctions and produces words like `kyA Apa` / `maiMne`, which the
voice mispronounces. The pipeline therefore does **not** transliterate by
default.

- `output.style: devanagari` — subtitles, reviewer, and TTS use `text_hi_dev`.
- `output.write_roman: true` — opt in to Roman Hinglish (`text_hi_roman`) for
  subtitle-only workflows. TTS still prefers Devanagari when it is present.

Generated line WAVs are named with a hash of the spoken text, voice, and speed,
so switching from Roman text to Devanagari automatically re-renders the stale
audio instead of reusing the old WAV.

## Voice policy

No voice cloning. All diarized speakers use one preset Indic Parler-TTS voice (`tts.voice`, default `Divya`) with an expressive description prompt. `tts.speaker_voice_map` can still map speakers to specific voice names if desired.

## NPU / GPU status

Not used. Inference is CPU-only with INT8/ONNX models on both Windows and WSL.

## Legal / ethical

Only process clips you have rights to. Preset voices only. See [docs/licenses.md](docs/licenses.md).
