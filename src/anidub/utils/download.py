"""Visible progress reporting for first-run model downloads.

Hugging Face disables tqdm when stderr is not a TTY, which hides multi-gigabyte
downloads in redirected logs. Setting ``TQDM_POSITION=-1`` forces the bars on.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

from anidub.utils.logging import console

os.environ.setdefault("TQDM_POSITION", "-1")


@contextmanager
def model_download(label: str, name: str, size_hint: str = "") -> Iterator[None]:
    """Log model load start/finish with elapsed time around a download block."""
    detail = f" ({size_hint})" if size_hint else ""
    console.print(f"[cyan]↓[/cyan] Loading {label}: [bold]{name}[/bold]{detail}")
    console.print(
        "  [dim]First run downloads weights; byte progress is shown below. "
        "Retries are automatic.[/dim]"
    )
    started = time.monotonic()
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        elapsed = time.monotonic() - started
        mark = "[green]+[/green]" if succeeded else "[red]-[/red]"
        verb = "ready" if succeeded else "failed"
        console.print(f"{mark} {label} {verb} in {elapsed:.1f}s")
