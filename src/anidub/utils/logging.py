from __future__ import annotations

import sys

from rich.console import Console

if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

console = Console()


def status(label: str, value: str, ok: bool | None = None) -> None:
    if ok is None:
        mark = "i"
    elif ok:
        mark = "+"
    else:
        mark = "-"
    console.print(f"[{mark}] {label}: [bold]{value}[/bold]")
