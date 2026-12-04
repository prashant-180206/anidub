"""AniDub: CPU-first English dub to Hindi (Devanagari) dub pipeline."""

from anidub.env import load_env

__version__ = "0.1.0"

# Make .env values (e.g. HF_TOKEN) available to every module and CLI command.
load_env()
