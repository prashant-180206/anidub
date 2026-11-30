"""Optional Gradio reviewer for Phase 4.

Edits are written back to ``manifest.json``. Re-run with ``--force`` to rebuild
audio from the edited manifest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from anidub.config import get
from anidub.utils.cache import read_json, write_json

LINE_HEADERS = ("id", "start", "end", "speaker", "text_en", "text_hi_roman", "voice_id")


def launch_reviewer(
    workspace: str | Path,
    config: dict[str, Any],
    *,
    host: str | None = None,
    port: int | None = None,
) -> None:
    """Start a local reviewer bound to the episode manifest."""
    try:
        import gradio as gr
    except ImportError:
        raise RuntimeError(
            "gradio is not installed; run 'uv sync --extra ui'."
        ) from None

    directory = Path(workspace)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = read_json(manifest_path)
    lines = list(manifest.get("lines") or [])
    initial_rows = [
        [line.get(header, "") for header in LINE_HEADERS] for line in lines
    ]
    speaker_map = json.dumps(manifest.get("speakers") or {}, ensure_ascii=False, indent=2)

    def save(table: Any, speakers_text: str) -> str:
        updated: list[dict[str, Any]] = []
        for row in table:
            record = dict(zip(LINE_HEADERS, row))
            record["id"] = int(record["id"])
            record["start"] = float(record["start"])
            record["end"] = float(record["end"])
            record["speaker"] = str(record["speaker"])
            record["text_en"] = str(record["text_en"])
            record["text_hi_roman"] = str(record["text_hi_roman"])
            record["voice_id"] = str(record["voice_id"] or "")
            updated.append(record)

        manifest["lines"] = updated
        manifest["speakers"] = json.loads(speakers_text or "{}")
        write_json(manifest_path, manifest)
        return f"Saved {len(updated)} lines to {manifest_path.name}"

    with gr.Blocks(title="AniDub reviewer") as demo:
        gr.Markdown(
            "# AniDub reviewer\n"
            "Edit timing, speaker labels, and Roman Hinglish text. "
            "Save, then re-run `anidub run --force` to rebuild audio."
        )
        table = gr.Dataframe(
            value=initial_rows,
            headers=list(LINE_HEADERS),
            interactive=True,
            wrap=True,
            label="Lines",
        )
        speaker_box = gr.Textbox(
            value=speaker_map,
            lines=8,
            label="Speaker → preset voice map (JSON)",
        )
        save_button = gr.Button("Save manifest", variant="primary")
        message = gr.Markdown()
        save_button.click(
            save,
            inputs=[table, speaker_box],
            outputs=[message],
        )

    demo.launch(
        server_name=host or str(get(config, "review.host", "127.0.0.1")),
        server_port=port or int(get(config, "review.port", 7860)),
    )
