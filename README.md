# AniDub

CPU-first pipeline that turns English-dubbed anime clips into **Roman Hinglish** dubbed clips with timestamps, speaker labels, SRT/ASS subtitles, and preset voices.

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
uv sync --extra separate       # audio-separator / ONNX MDX-Net Voc_FT
uv sync --extra diarize        # pyannote community-1 (needs HF_TOKEN)
uv sync --extra translate      # transformers + IndicTrans2 + IndicTransToolkit
uv sync --extra transliterate  # IndicXlit (optional romanizer)
uv sync --extra tts            # Kokoro preset voices
uv sync --extra ui             # Gradio reviewer
uv sync --extra align          # optional WhisperX alignment (unused by default)
uv sync --extra separate-demucs # optional Demucs fallback (unused by default)
```

Install everything with `uv sync --all-extras`, or just the Phase 1 stack:

```powershell
uv sync --extra dev --extra audio --extra asr --extra separate --extra diarize
```

## System tools

- **FFmpeg**: `uv sync --extra audio` installs a bundled binary via `imageio-ffmpeg`. No system install needed.
- **ffprobe**: optional; `anidub probe` falls back to parsing `ffmpeg -i`.
- **rubberband**: optional; on Windows the pipeline uses FFmpeg `atempo` instead.
- **espeak-ng**: optional; needed only by some Kokoro Hindi G2P backends.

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

# Edit lines, speakers, and timings
uv run anidub review --episode full-jfk
```

Phase outputs in `work/episodes/<id>/`:

```text
source.wav, vocals.wav, bg.wav
asr.json, asr.source.json, diarization.json
lines.en.json, lines.en.srt, lines.en.ass
lines.hinglish.json, lines.hinglish.srt, lines.hinglish.ass   (phase 2+)
tts/tts_result.json, tts/line_*.wav, tts/fitted_*.wav          (phase 3+)
timing_result.json, dub_only.wav                               (phase 3+)
final.mp4                                                      (phase 4+)
manifest.json, qc_report.json
```

Stages are cached, so changing translation does not repeat separation or ASR. `--force` recomputes everything.

## Voice policy

No voice cloning. Each diarized speaker maps to one preset Kokoro voice from `tts.speaker_voice_map`:

- `hf_alpha` — female warm
- `hf_beta` — female bright
- `hm_omega` — male deep
- `hm_psi` — male soft

## NPU / GPU status

Not used. Inference is CPU-only with INT8/ONNX models on both Windows and WSL.

## Legal / ethical

Only process clips you have rights to. Preset voices only. See [docs/licenses.md](docs/licenses.md).
