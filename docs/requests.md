# Basic requests

This file records the current CLI requests and the future HTTP/UI request shapes we will use.

## CLI requests (available now)

Run from the project folder (PowerShell or WSL with Windows `uv.exe`):

```powershell
# Check Python, uv, ffmpeg, optional extras
uv run anidub check-env

# Inspect a source clip without processing it
uv run anidub probe work/inputs/sample.mp4

# Create an episode workspace
uv run anidub init-episode sample-01

# Show plan / request docs
uv run anidub plan
uv run anidub requests

# Phase 1: separate + ASR + diarize + English subtitle lines
uv run anidub run work/inputs/sample.mp4 --episode sample-01

# All phases: Hinglish subtitles, preset-voice dub, final mix
uv run anidub run work/inputs/sample.mp4 --episode sample-01 --phases 1,2,3,4

# Force all stages to recompute instead of using cached artifacts
uv run anidub run work/inputs/sample.mp4 --episode sample-01 --force

# Process every clip in a directory
uv run anidub batch work/inputs --phases 1,2,3,4

# Download models and edit an episode
uv run anidub prefetch-models
uv run anidub review --episode sample-01
```

`anidub batch` writes `work/episodes/batch_summary.json` with per-clip results and failures.

Outputs in `work/episodes/<id>/` depend on `pipeline.phases`:

```text
Phase 1: source.wav, vocals.wav, bg.wav, separation.json,
         asr.json, asr.source.json,
         diarization.json, lines.en.json, lines.en.srt, lines.en.ass
Phase 2: lines.hinglish.json, lines.hinglish.srt, lines.hinglish.ass
Phase 3: tts/tts_result.json, tts/line_*.wav, tts/fitted_*.wav,
         timing_result.json, dub_only.wav
Phase 4: final.mp4
Always:  manifest.json, qc_report.json
```

## HTTP API requests (planned for Phase 4)

A small FastAPI service will expose the same pipeline. Planned endpoints:

### `POST /jobs`

Start a dubbing job.

```http
POST http://127.0.0.1:8000/jobs
Content-Type: application/json
```

```json
{
  "episode_id": "sample-01",
  "input_path": "C:\\Dev\\Projects\\Anidub\\work\\inputs\\sample.mp4",
  "config_path": "configs/default.yaml",
  "overrides": {
    "diarization.num_speakers": 4,
    "tts.speaker_voice_map": {
      "SPEAKER_00": "hf_alpha",
      "SPEAKER_01": "hm_omega"
    }
  }
}
```

Response:

```json
{
  "job_id": "sample-01",
  "status": "queued",
  "workspace": "work/episodes/sample-01"
}
```

### `GET /jobs/{job_id}`

```http
GET http://127.0.0.1:8000/jobs/sample-01
```

```json
{
  "job_id": "sample-01",
  "status": "running",
  "stage": "asr",
  "progress": 0.45
}
```

### `GET /jobs/{job_id}/manifest`

Return the editable transcript/translation manifest.

```json
{
  "lines": [
    {
      "id": 1,
      "start": 12.4,
      "end": 14.9,
      "speaker": "SPEAKER_00",
      "text_en": "You knew this would happen.",
      "text_hi_dev": "तुम जानते थे कि ऐसा होगा।",
      "text_hi_roman": "tum jaante the ki aisa hoga."
    }
  ]
}
```

### `PATCH /jobs/{job_id}/manifest`

Edit translations, speaker names, or timings, then regenerate only affected lines.

```http
PATCH http://127.0.0.1:8000/jobs/sample-01/manifest
Content-Type: application/json
```

```json
{
  "line_updates": [
    {
      "id": 1,
      "text_hi_roman": "tumhe pata tha na ki yeh hoga."
    }
  ],
  "regenerate_tts": true,
  "remux": true
}
```

## Gradio reviewer requests (planned)

- Upload clip → create episode workspace.
- Edit speaker map: `SPEAKER_00 → Character A → hf_alpha`.
- Edit any English/Hinglish line.
- Nudge line start/end by milliseconds.
- Click **Regenerate changed lines**.
- Click **Re-mux final video**.

## Validation requests

Before scaling past 4–5 minutes, every test clip should produce:

```text
work/episodes/<id>/final.mp4
work/episodes/<id>/dub_only.wav
work/episodes/<id>/lines.en.srt
work/episodes/<id>/lines.hinglish.srt
work/episodes/<id>/lines.hinglish.ass
work/episodes/<id>/manifest.json
work/episodes/<id>/qc_report.json
```

`qc_report.json` must include per-line stretch factors, drift, speaker, voice, and any separation fallback used.
