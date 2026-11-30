from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from anidub.config import get
from anidub.models import Line, Word

_SENTENCE_ENDINGS = (".", "!", "?", "…", "۔", "。", "！", "？")


def _coerce_word(item: Word | dict[str, Any]) -> Word:
    if isinstance(item, Word):
        return item
    return Word.from_dict(item)


def is_sentence_end(text: str) -> bool:
    stripped = text.rstrip()
    return bool(stripped) and stripped[-1] in _SENTENCE_ENDINGS


def merge_words(
    words: Iterable[Word | dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> list[Line]:
    """Group word-level ASR output into subtitle lines."""
    cfg = config or {}
    max_chars = int(get(cfg, "subtitles.max_chars", 90))
    max_words = int(get(cfg, "subtitles.max_words", 16))
    max_gap_s = float(get(cfg, "subtitles.max_gap_s", 0.35))

    ordered = sorted((_coerce_word(word) for word in words), key=lambda word: word.start)
    lines: list[Line] = []
    buffer: list[Word] = []

    def flush() -> None:
        if not buffer:
            return
        start = buffer[0].start
        end = buffer[-1].end
        speaker = buffer[0].speaker
        text = " ".join(word.text.strip() for word in buffer if word.text.strip())
        lines.append(
            Line(
                id=len(lines) + 1,
                start=round(start, 3),
                end=round(end, 3),
                speaker=speaker,
                text_en=text,
                meta={"word_count": len(buffer)},
            )
        )
        buffer.clear()

    for word in ordered:
        if buffer:
            gap = word.start - buffer[-1].end
            projected_text = " ".join(
                item.text.strip() for item in [*buffer, word] if item.text.strip()
            )
            must_break = (
                word.speaker != buffer[0].speaker
                or gap > max_gap_s
                or len(buffer) + 1 > max_words
                or len(projected_text) > max_chars
            )
            if must_break:
                flush()

        buffer.append(word)
        if is_sentence_end(word.text):
            flush()

    flush()
    return lines
