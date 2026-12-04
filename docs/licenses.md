# License notes

Verify current model cards before any redistribution or commercial release. This table is a planning aid, not legal advice.

| Component | License / condition | Project usage |
|---|---|---|
| `ffmpeg` | LGPL/GPL build depending on distro | System tool; not redistributed |
| `rubberband` | GPL | System tool; used via CLI |
| Demucs v4 | MIT | Primary separation backend |
| UVR MDX-Net / BS-RoFormer checkpoints | Check individual model cards | Optional ONNX separation fallback |
| ClearerVoice-Studio models | Check individual model cards | Optional denoise |
| faster-whisper | MIT | ASR engine |
| OpenAI Whisper weights | MIT | ASR weights |
| WhisperX | BSD-2 | Alignment helper |
| pyannote.audio code | MIT | Diarization toolkit |
| pyannote community-1 weights | CC-BY-4.0; HF user conditions | Diarization weights; needs HF token |
| IndicTrans2 | AI4Bharat model card | Translation |
| IndicXlit | MIT | Optional Roman subtitle transliteration |
| `indic-transliteration` | Check PyPI/package metadata | Optional Roman subtitle transliteration |
| Kokoro-82M | Apache-2.0 | Preset Hindi TTS voices |
| misaki | Check package metadata | Kokoro G2P |
| IndicF5 | MIT per maintainers, gated, voice-cloning permission required | Not used in v1 |
| Gradio | Apache-2.0 | Reviewer UI |

## Project rules

- No voice cloning in v1.
- No redistribution of anime source clips.
- No redistribution of character voice references.
- Keep generated artifacts in gitignored `work/episodes/`.
- Attribute models in final project docs if outputs are published.
