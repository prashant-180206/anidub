"""Speaker diarization stage.

Phase 1: ``pyannote/speaker-diarization-community-1`` on CPU, with a manual
turn map fallback when the Hugging Face token or model is unavailable.

Community-1 is the best open-source pyannote pipeline and also exposes an
*exclusive* diarization (exactly one speaker per instant).  We prefer that
output because overlapping turn fragments were the main source of words being
labelled with the wrong speaker.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anidub.config import get
from anidub.models import Word
from anidub.utils.cache import read_json
from anidub.utils.download import model_download

# Bump when turn post-processing or the selected pyannote output changes so old
# caches are not silently reused with the previous, worse speaker labels.
CACHE_VERSION = 3


@dataclass(slots=True)
class DiarizationResult:
    turns: list[dict[str, Any]]
    words: list[Word]
    speakers: list[str]
    backend: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": CACHE_VERSION,
            "backend": self.backend,
            "speakers": self.speakers,
            "turns": self.turns,
            "warnings": self.warnings,
        }


def diarization_from_dict(data: dict[str, Any], words: list[Word]) -> DiarizationResult:
    """Load cached turns and re-apply them to fresh ASR words."""
    version = int(data.get("version", 0) or 0)
    if version < CACHE_VERSION:
        raise ValueError(
            f"stale diarization cache (version {version} < {CACHE_VERSION})"
        )
    turns = list(data.get("turns") or [])
    assigned = assign_words_to_turns(words, turns)
    speakers = sorted({word.speaker for word in assigned})
    return DiarizationResult(
        turns=turns,
        words=assigned,
        speakers=speakers,
        backend=str(data.get("backend", "cache")),
        warnings=list(data.get("warnings") or []),
    )


def overlap_s(word: Word, turn: dict[str, Any]) -> float:
    """Overlap in seconds between a word and a speaker turn."""
    return max(0.0, min(word.end, float(turn["end"])) - max(word.start, float(turn["start"])))


def distance_s(word: Word, turn: dict[str, Any]) -> float:
    """Distance from the word midpoint to a turn interval."""
    start = float(turn["start"])
    end = float(turn["end"])
    midpoint = (word.start + word.end) / 2
    if start <= midpoint <= end:
        return 0.0
    return min(abs(midpoint - start), abs(midpoint - end))


def _best_turn(word: Word, turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the turn that owns the word midpoint, then fall back to overlap."""
    midpoint = (word.start + word.end) / 2
    containing = [
        turn
        for turn in turns
        if float(turn["start"]) <= midpoint <= float(turn["end"])
    ]
    candidates = containing or turns
    return max(
        candidates,
        key=lambda turn: (overlap_s(word, turn), -distance_s(word, turn)),
    )


def assign_words_to_turns(
    words: Iterable[Word],
    turns: Iterable[dict[str, Any]],
) -> list[Word]:
    """Assign each word to the speaker turn that owns its midpoint.

    Exclusive diarization gives non-overlapping turns, so the midpoint is
    unambiguous.  For legacy overlapping turns the containing turn with the
    largest word overlap wins, and words in gaps go to the nearest turn.
    """
    turn_list = list(turns)
    if not turn_list:
        return list(words)

    assigned: list[Word] = []
    for word in words:
        best = _best_turn(word, turn_list)
        assigned.append(
            Word(
                start=word.start,
                end=word.end,
                text=word.text,
                speaker=str(best.get("speaker", "UNKNOWN")),
                confidence=word.confidence,
            )
        )
    return assigned


def smooth_turns(
    turns: Iterable[dict[str, Any]],
    *,
    min_turn_s: float = 0.0,
    merge_gap_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Remove sub-word flickers and merge adjacent turns by the same speaker.

    Pyannote occasionally emits a 10-50 ms turn for the "other" speaker in the
    middle of continuous speech.  Those slivers used to split a subtitle line
    and switch the TTS voice for a single word, which is exactly the behaviour
    that made speaker recognition look broken.
    """
    ordered = sorted(
        (
            {
                "start": float(turn["start"]),
                "end": float(turn["end"]),
                "speaker": str(turn["speaker"]),
            }
            for turn in turns
            if float(turn["end"]) > float(turn["start"])
        ),
        key=lambda turn: (turn["start"], turn["end"]),
    )

    # Drop tiny turns sandwiched between turns of another, consistent speaker.
    changed = True
    while changed:
        changed = False
        filtered: list[dict[str, Any]] = []
        for index, turn in enumerate(ordered):
            duration = turn["end"] - turn["start"]
            previous = filtered[-1] if filtered else None
            following = ordered[index + 1] if index + 1 < len(ordered) else None
            if (
                duration < min_turn_s
                and previous is not None
                and following is not None
                and previous["speaker"] == following["speaker"] != turn["speaker"]
            ):
                changed = True
                continue
            filtered.append(dict(turn))
        ordered = filtered

    # Merge consecutive turns from the same speaker, including short gaps.
    merged: list[dict[str, Any]] = []
    for turn in ordered:
        if (
            merged
            and merged[-1]["speaker"] == turn["speaker"]
            and turn["start"] - merged[-1]["end"] <= merge_gap_s
        ):
            merged[-1]["end"] = max(merged[-1]["end"], turn["end"])
            continue
        merged.append(dict(turn))

    for turn in merged:
        turn["start"] = round(turn["start"], 3)
        turn["end"] = round(turn["end"], 3)
    return merged


def manual_turns(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Read optional ``diarization.manual_turns`` entries from config."""
    result: list[dict[str, Any]] = []
    for item in get(config, "diarization.manual_turns", []) or []:
        result.append(
            {
                "start": float(item["start"]),
                "end": float(item["end"]),
                "speaker": str(item["speaker"]),
            }
        )
    return result


def _turns_from_iterator(iterator: Iterator[Any]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for item in iterator:
        try:
            turn, speaker = item
        except (TypeError, ValueError):
            continue
        start = float(turn.start)
        end = float(turn.end)
        if end <= start:
            continue
        turns.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "speaker": str(speaker),
            }
        )
    return turns


def _collect_turns(
    output: Any,
    *,
    exclusive: bool,
) -> tuple[list[dict[str, Any]], bool]:
    """Return turns from the exclusive annotation when available."""
    if exclusive:
        annotation = getattr(output, "exclusive_speaker_diarization", None)
        if annotation is not None:
            try:
                exclusive_turns = _turns_from_iterator(iter(annotation))
            except TypeError:
                exclusive_turns = []
            if exclusive_turns:
                return exclusive_turns, True

    annotation = getattr(output, "speaker_diarization", None)
    if annotation is not None:
        try:
            turns = _turns_from_iterator(iter(annotation))
        except TypeError:
            turns = []
        if turns:
            return turns, False

    itertracks = getattr(output, "itertracks", None)
    if itertracks is None:
        raise RuntimeError("pyannote output has no speaker turns")
    return _turns_from_iterator(itertracks(yield_label=True)), False


def _line_groups(
    words: Iterable[Word],
    config: dict[str, Any] | None = None,
) -> list[list[Word]]:
    """Split ASR words into subtitle-sized utterance groups.

    Reusing the same segmentation as the subtitle merger avoids gluing several
    speakers into one embedding when their lines are separated by short pauses.
    """
    from anidub.pipeline.merge_lines import merge_words

    ordered = sorted(words, key=lambda word: (word.start, word.end))
    lines = merge_words(ordered, config)
    groups: list[list[Word]] = [[] for _ in lines]
    index = 0
    for word in ordered:
        midpoint = (word.start + word.end) / 2
        while index < len(lines) - 1 and midpoint > lines[index].end:
            index += 1
        groups[index].append(word)
    return [group for group in groups if group]


def _resample_audio(
    data: Any,
    source_rate: int,
    target_rate: int,
) -> Any:
    """Resample audio for speaker embeddings (numpy stays optional)."""
    import numpy as np

    if source_rate == target_rate or len(data) == 0:
        return data
    try:
        from math import gcd

        from scipy.signal import resample_poly

        factor = gcd(source_rate, target_rate)
        return resample_poly(
            data,
            target_rate // factor,
            source_rate // factor,
        ).astype(np.float32)
    except (ImportError, ValueError):
        count = max(1, round(len(data) * target_rate / source_rate))
        old_axis = np.linspace(0, len(data) - 1, len(data))
        new_axis = np.linspace(0, len(data) - 1, count)
        return np.interp(new_axis, old_axis, data).astype(np.float32)


def _embed_utterances(
    input_wav: str | Path,
    utterances: list[dict[str, float]],
    embedding: Any,
    *,
    max_window_s: float = 6.0,
    min_window_s: float = 0.5,
) -> Any:
    """Compute one normalised speaker embedding per utterance."""
    import numpy as np
    import soundfile as sf
    import torch

    audio, sample_rate = sf.read(str(input_wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    target_rate = int(embedding.sample_rate)
    if int(sample_rate) != target_rate:
        audio = _resample_audio(audio, int(sample_rate), target_rate)

    vectors = []
    for utterance in utterances:
        start = max(0, round(float(utterance["start"]) * target_rate))
        end = min(len(audio), round(float(utterance["end"]) * target_rate))
        segment = audio[start:end]
        if segment.size == 0:
            return None

        max_samples = int(max_window_s * target_rate)
        if segment.size > max_samples:
            offset = (segment.size - max_samples) // 2
            segment = segment[offset : offset + max_samples]

        min_samples = int(min_window_s * target_rate)
        if segment.size < min_samples:
            repeats = int(np.ceil(min_samples / max(1, segment.size)))
            segment = np.tile(segment, repeats)[:min_samples]

        waveform = torch.from_numpy(
            np.asarray(segment, dtype=np.float32)
        ).unsqueeze(0).unsqueeze(0)
        with np.errstate(all="ignore"):
            vector = np.asarray(embedding(waveform)[0], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0.0:
            return None
        vectors.append(vector / norm)

    if not vectors:
        return None
    return np.stack(vectors)


def _map_clusters_to_speakers(
    clusters: Any,
    groups: list[list[Word]],
    turns: list[dict[str, Any]],
    original_speakers: list[str],
) -> dict[int, str]:
    """Keep the familiar SPEAKER_xx labels after re-clustering."""
    from collections import Counter

    evidence: dict[int, Counter[str]] = {}
    for group, cluster in zip(groups, clusters):
        counts = Counter(
            str(_best_turn(word, turns).get("speaker", "UNKNOWN")) for word in group
        )
        evidence.setdefault(int(cluster), Counter()).update(counts)

    mapping: dict[int, str] = {}
    used: set[str] = set()
    for cluster in sorted(evidence, key=lambda key: -sum(evidence[key].values())):
        for label, _ in evidence[cluster].most_common():
            if label not in used:
                mapping[cluster] = label
                used.add(label)
                break

    next_index = 0
    for cluster in evidence:
        if cluster in mapping:
            continue
        free = [label for label in original_speakers if label not in used]
        if free:
            mapping[cluster] = free[0]
            used.add(free[0])
            continue
        candidate = f"SPEAKER_{next_index:02d}"
        while candidate in used:
            next_index += 1
            candidate = f"SPEAKER_{next_index:02d}"
        mapping[cluster] = candidate
        used.add(candidate)
    return mapping


def _refine_turns_with_embeddings(
    turns: list[dict[str, Any]],
    words: list[Word],
    input_wav: str | Path,
    config: dict[str, Any],
    pipeline: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Re-assign whole utterances by speaker embedding.

    Pyannote's frame-level clustering can label a long block as one speaker
    while a short question/answer exchange inside it clearly alternates.  A
    global pass over utterance embeddings is much more stable for those cases.
    """
    warnings: list[str] = []
    if not get(config, "diarization.embedding_refine", True):
        return turns, warnings

    original_speakers = sorted({turn["speaker"] for turn in turns})
    if len(original_speakers) < 2:
        return turns, warnings

    embedding = getattr(pipeline, "_embedding", None)
    if embedding is None:
        return turns, warnings

    groups = _line_groups(words, config)
    if len(groups) < len(original_speakers) * 2:
        return turns, warnings

    utterances = [
        {"start": group[0].start, "end": group[-1].end} for group in groups
    ]
    try:
        vectors = _embed_utterances(
            input_wav,
            utterances,
            embedding,
            max_window_s=float(get(config, "diarization.refine_window_s", 6.0)),
        )
    except (ImportError, RuntimeError, OSError, ValueError, TypeError) as exc:
        warnings.append(f"Speaker embedding refinement skipped ({exc}).")
        return turns, warnings
    if vectors is None:
        warnings.append("Speaker embedding refinement skipped; keeping pyannote turns.")
        return turns, warnings

    try:
        from sklearn.cluster import AgglomerativeClustering
    except ImportError:
        warnings.append(
            "Speaker embedding refinement needs scikit-learn; keeping pyannote turns."
        )
        return turns, warnings

    speakers = len(original_speakers)
    num_speakers = get(config, "diarization.num_speakers", None)
    if num_speakers is not None:
        speakers = int(num_speakers)
    max_speakers = int(get(config, "diarization.max_speakers", speakers) or speakers)
    speakers = max(2, min(speakers, max_speakers, len(groups)))

    # Short exclamations ("Really?", "I did.") are too brief to cluster
    # reliably on their own, but they still get an embedding and are assigned
    # to the nearest cluster centroid below.
    min_line_s = float(get(config, "diarization.refine_min_line_s", 0.6))
    selected = [
        index
        for index, group in enumerate(groups)
        if group[-1].end - group[0].start >= min_line_s
    ]
    if len(selected) < speakers:
        selected = list(range(len(groups)))
    selected_vectors = vectors[selected]

    try:
        clusters = AgglomerativeClustering(
            n_clusters=speakers,
            metric="cosine",
            linkage="average",
        ).fit_predict(selected_vectors)
    except (ValueError, TypeError) as exc:
        warnings.append(f"Speaker embedding refinement skipped ({exc}).")
        return turns, warnings

    mapping = _map_clusters_to_speakers(
        clusters,
        [groups[index] for index in selected],
        turns,
        original_speakers,
    )

    import numpy as np

    centroids = []
    for cluster in range(speakers):
        members = selected_vectors[clusters == cluster]
        centroid = members.mean(axis=0) if len(members) else np.zeros(vectors.shape[1])
        norm = float(np.linalg.norm(centroid))
        centroids.append(centroid / norm if norm > 0 else centroid)
    centroids_array = np.stack(centroids)

    cluster_for_line = {
        index: int(cluster) for index, cluster in zip(selected, clusters)
    }
    labels: list[str] = []
    for index, vector in enumerate(vectors):
        cluster = cluster_for_line.get(index)
        if cluster is None:
            cluster = int(np.argmax(centroids_array @ vector))
        labels.append(mapping[cluster])

    merge_gap_s = float(get(config, "diarization.merge_gap_s", 0.2))

    refined: list[dict[str, Any]] = []
    for group, speaker in zip(groups, labels):
        start = float(group[0].start)
        end = float(group[-1].end)
        if (
            refined
            and refined[-1]["speaker"] == speaker
            and start - refined[-1]["end"] <= merge_gap_s
        ):
            refined[-1]["end"] = max(refined[-1]["end"], round(end, 3))
            continue
        refined.append(
            {"start": round(start, 3), "end": round(end, 3), "speaker": speaker}
        )

    warnings.append(
        f"Speaker labels refined from {len(groups)} utterance embeddings."
    )
    return refined, warnings


def _run_pyannote(
    input_wav: str | Path,
    config: dict[str, Any],
    words: list[Word] | None = None,
) -> tuple[list[dict[str, Any]], list[str], str, list[str]]:
    """Run pyannote and return normalised turns, speaker IDs, backend, warnings."""
    from pyannote.audio import Pipeline

    token_env = str(get(config, "diarization.token_env", "HF_TOKEN"))
    token = os.environ.get(token_env)
    if not token:
        raise RuntimeError(f"{token_env} is not set")

    model = str(
        get(config, "diarization.model", "pyannote/speaker-diarization-community-1", )
    )
    requested = str(get(config, "diarization.device", "NPU") or "NPU")
    runtime_device = "cpu"
    try:
        import torch
        ru = requested.strip().upper()
        if ru == "GPU" and torch.cuda.is_available():
            runtime_device = "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available() and ru in {"NPU", "GPU", "AUTO"}:
            runtime_device = "xpu"
        # Intel NPU is not a native PyTorch device for pyannote.
    except Exception:
        runtime_device = "cpu"

    with model_download("Diarization model", model, f"~100 MB, device={runtime_device} (requested={requested})"):
        pipeline = Pipeline.from_pretrained(model, token=token)
    if pipeline is None:
        raise RuntimeError(f"Could not load pyannote model: {model}")

    if runtime_device != "cpu":
        try:
            import torch

            pipeline.to(torch.device(runtime_device))
        except (ImportError, RuntimeError, OSError, ValueError):
            pass  # CPU remains the safe default.

    kwargs: dict[str, Any] = {}
    num_speakers = get(config, "diarization.num_speakers", None)
    if num_speakers is not None:
        kwargs["num_speakers"] = int(num_speakers)
    else:
        for key, dotted in (
            ("min_speakers", "diarization.min_speakers"),
            ("max_speakers", "diarization.max_speakers"),
        ):
            value = get(config, dotted, None)
            if value is not None:
                kwargs[key] = int(value)

    # pyannote 4.x uses torchcodec to read file paths. Its native library often
    # fails to load on Windows, so decode with soundfile and pass a waveform.
    try:
        import soundfile as sf
        import torch

        audio, sample_rate = sf.read(str(input_wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        waveform = {
            "waveform": torch.from_numpy(audio).unsqueeze(0),
            "sample_rate": int(sample_rate),
        }
        output = pipeline(waveform, **kwargs)
    except (ImportError, RuntimeError, OSError, TypeError):
        output = pipeline(str(input_wav), **kwargs)

    exclusive = bool(get(config, "diarization.exclusive", True))
    turns, used_exclusive = _collect_turns(output, exclusive=exclusive)
    turns = smooth_turns(
        turns,
        min_turn_s=float(get(config, "diarization.min_turn_s", 0.12)),
        merge_gap_s=float(get(config, "diarization.merge_gap_s", 0.2)),
    )
    extra_warnings: list[str] = []
    if words:
        try:
            turns, extra_warnings = _refine_turns_with_embeddings(
                turns, words, input_wav, config, pipeline
            )
        except Exception as exc:  # noqa: BLE001 - refinement must never block diarization
            extra_warnings.append(f"Speaker embedding refinement skipped ({exc}).")
    speakers = sorted({turn["speaker"] for turn in turns})
    backend = "pyannote-exclusive" if used_exclusive else "pyannote"
    if extra_warnings and any("refined" in warning for warning in extra_warnings):
        backend += "+embedding"
    return turns, speakers, backend, extra_warnings


def assign_speakers(
    input_wav: str | Path,
    words: list[Word],
    config: dict[str, Any],
    *,
    cache_path: str | Path | None = None,
) -> DiarizationResult:
    """Diarize a WAV and attach speaker IDs to ASR words."""
    warnings: list[str] = []
    if cache_path is not None:
        cached = Path(cache_path)
        if cached.exists():
            try:
                return diarization_from_dict(read_json(cached), words)
            except (OSError, ValueError, KeyError) as exc:
                warnings.append(f"Ignoring cached diarization ({exc}).")

    fallback_turns = manual_turns(config)
    backend = "manual"

    if not get(config, "diarization.enabled", True):
        warnings.append("Diarization disabled; words stay labelled UNKNOWN.")
        fallback_turns = []
    else:
        try:
            fallback_turns, _, backend, refine_warnings = _run_pyannote(
                input_wav, config, words
            )
            warnings.extend(refine_warnings)
        except Exception as exc:  # noqa: BLE001 - token/model issues must not block Phase 1
            warnings.append(
                f"pyannote diarization unavailable ({exc}); "
                "using manual turns when configured."
            )

    assigned = assign_words_to_turns(words, fallback_turns)
    speakers = sorted({word.speaker for word in assigned})

    if not backend.startswith("pyannote") and not fallback_turns:
        warnings.append("No speaker turns available; all words stay UNKNOWN.")

    return DiarizationResult(
        turns=fallback_turns,
        words=assigned,
        speakers=speakers,
        backend=backend,
        warnings=warnings,
    )
