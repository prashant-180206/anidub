from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Word:
    start: float
    end: float
    text: str
    speaker: str = "UNKNOWN"
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Word:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data["text"]),
            speaker=str(data.get("speaker", "UNKNOWN")),
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass(slots=True)
class Transcript:
    text: str
    words: list[Word]
    language: str = "en"
    model: str = ""
    duration: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "words": [word.to_dict() for word in self.words],
            "language": self.language,
            "model": self.model,
            "duration": round(self.duration, 3),
            "warnings": self.warnings,
        }


@dataclass(slots=True)
class Line:
    id: int
    start: float
    end: float
    speaker: str
    text_en: str
    text_hi_dev: str | None = None
    text_hi_roman: str | None = None
    voice_id: str | None = None
    dub_start: float | None = None
    dub_end: float | None = None
    drift_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration"] = round(self.duration, 3)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Line:
        return cls(
            id=int(data["id"]),
            start=float(data["start"]),
            end=float(data["end"]),
            speaker=str(data.get("speaker", "UNKNOWN")),
            text_en=str(data.get("text_en", "")),
            text_hi_dev=data.get("text_hi_dev"),
            text_hi_roman=data.get("text_hi_roman"),
            voice_id=data.get("voice_id"),
            dub_start=data.get("dub_start"),
            dub_end=data.get("dub_end"),
            drift_ms=float(data.get("drift_ms", 0.0)),
            meta=dict(data.get("meta") or {}),
        )


@dataclass(slots=True)
class EpisodeManifest:
    episode_id: str
    input_path: str
    workspace: str
    lines: list[Line] = field(default_factory=list)
    speakers: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "input_path": self.input_path,
            "workspace": self.workspace,
            "speakers": self.speakers,
            "warnings": self.warnings,
            "lines": [line.to_dict() for line in self.lines],
        }
