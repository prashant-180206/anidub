"""Load the project's ``.env`` file into ``os.environ``.

The repository root is used so the token works no matter which directory the
CLI is invoked from. Real environment variables take precedence, so CI/secret
managers can override the file without editing it.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Hugging Face hides tqdm bars when output is redirected. Force them on so
# multi-gigabyte model downloads show byte progress in logs.
os.environ.setdefault("TQDM_POSITION", "-1")


def load_env(*, override: bool = False) -> Path | None:
    """Load ``.env`` and return its path, or ``None`` when it is absent."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a base dependency
        return None

    path = ROOT / ".env"
    if not path.exists():
        return None
    load_dotenv(path, override=override)
    return path


def mask_token(value: str | None) -> str:
    """Return a safe, short representation of a token for display."""
    if not value:
        return "<not set>"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"
