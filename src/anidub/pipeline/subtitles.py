from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from anidub.config import get
from anidub.models import Line
from anidub.utils.cache import ensure_dir, write_json


def srt_time(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def ass_time(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    secs, centis = divmod(remainder, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{centis:02d}"


def display_text(line: Line, style: str = "roman_hinglish") -> str:
    if style == "roman_hinglish":
        return line.text_hi_roman or line.text_en
    if style == "devanagari":
        return line.text_hi_dev or line.text_hi_roman or line.text_en
    return line.text_en


def format_srt(lines: Iterable[Line], style: str = "roman_hinglish") -> str:
    blocks: list[str] = []
    for line in lines:
        text = display_text(line, style).replace("\n", " ")
        blocks.append(
            f"{line.id}\n{srt_time(line.start)} --> {srt_time(line.end)}\n{text}\n"
        )
    return "\n".join(blocks)


def _ass_color(speaker: str) -> str:
    palette = (
        "&H0000FFFF&",  # yellow
        "&H00FFBB00&",  # green
        "&H00FF99FF&",  # pink
        "&H000080FF&",  # orange
        "&H00FFFFFF&",  # white
    )
    index = sum(ord(char) for char in speaker) % len(palette)
    return palette[index]


def format_ass(lines: Iterable[Line], style: str = "roman_hinglish") -> str:
    header = """[Script Info]
Title: AniDub Roman Hinglish
ScriptType: v4.00+
WrapStyle: 2
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,64,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for line in lines:
        text = display_text(line, style).replace("\n", "\\N").replace(",", "，")
        colour = _ass_color(line.speaker)
        events.append(
            f"Dialogue: 0,{ass_time(line.start)},{ass_time(line.end)},Default,"
            f"{line.speaker},0,0,0,,{{\\c{colour}}}{text}"
        )
    return header + "\n".join(events) + "\n"


def write_subtitles(
    lines: Iterable[Line],
    workspace: str | Path,
    config: dict[str, Any],
    *,
    basename: str = "lines",
) -> dict[str, Path]:
    """Write enabled subtitle formats and the JSON manifest."""
    directory = ensure_dir(workspace)
    line_list = list(lines)
    style = str(get(config, "output.style", "roman_hinglish"))
    written: dict[str, Path] = {}

    if get(config, "output.formats.srt", True):
        path = directory / f"{basename}.{style}.srt"
        path.write_text(format_srt(line_list, style), encoding="utf-8")
        written["srt"] = path

    if get(config, "output.formats.ass", True):
        path = directory / f"{basename}.{style}.ass"
        path.write_text(format_ass(line_list, style), encoding="utf-8")
        written["ass"] = path

    if get(config, "output.formats.json", True):
        path = directory / f"{basename}.{style}.json"
        write_json(path, [line.to_dict() for line in line_list])
        written["json"] = path

    return written
