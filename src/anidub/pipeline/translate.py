"""English -> Hindi translation stage.

Phase 2: IndicTrans2 200M via Hugging Face/ONNX-friendly transformers. Output
stays in Devanagari, which the TTS stage consumes directly.
Roman Hinglish transliteration is optional (``output.write_roman``) for
subtitle-only workflows. All model imports are lazy so the pure text helpers
stay usable on a minimal install.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from anidub.config import get, resolve_path
from anidub.models import Line
from anidub.utils.cache import read_json
from anidub.utils.download import model_download

_ITRANS_FIXES = (
    ("RRi", "ri"),
    ("~n", "n"),
    ("~", "n"),
    ("aa", "a"),
    ("ii", "i"),
    ("uu", "u"),
    ("।", "."),
    ("(", " "),
    (")", " "),
)


@dataclass(slots=True)
class TranslationResult:
    lines: list[Line]
    backend: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "warnings": self.warnings,
            "lines": [line.to_dict() for line in self.lines],
        }


def load_glossary(config: dict[str, Any]) -> dict[str, str]:
    """Flatten the names/terms sections of a show glossary into one mapping."""
    path_value = get(config, "translation.glossary", "configs/glossary.yaml")
    if not path_value:
        return {}
    path = resolve_path(str(path_value))
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return {}

    terms: dict[str, str] = {}
    for section in ("names", "terms"):
        for key, value in (data.get(section) or {}).items():
            terms[str(key)] = str(value)
    return terms


def apply_glossary(text: str, glossary: dict[str, str]) -> str:
    """Normalise glossary terms in English text before translation."""
    result = text
    for source, target in glossary.items():
        result = re.sub(
            rf"\b{re.escape(source)}\b",
            target,
            result,
            flags=re.IGNORECASE,
        )
    return result


def normalise_itrans(text: str) -> str:
    """Turn ITRANS transliteration into readable Roman Hinglish."""
    result = text
    for source, target in _ITRANS_FIXES:
        result = result.replace(source, target)
    result = re.sub(r"[\\^]", "", result)
    result = re.sub(r"\s+([,.:!?])", r"\1", result)
    result = re.sub(r"\s{2,}", " ", result)
    return result.strip()


def romanize_devanagari(text: str, backend: str = "indic_transliteration") -> str:
    """Romanise Devanagari text; falls back to the original text on failure."""
    if not text.strip():
        return text
    try:
        if backend == "indicxlit":
            from ai4bharat_transliteration import transliterate  # type: ignore[import-not-found]

            return str(transliterate(text, src="hi", tgt="en"))
        from indic_transliteration.sanscript import transliterate

        return normalise_itrans(transliterate(text, "devanagari", "itrans"))
    except Exception:  # noqa: BLE001 - transliteration helpers differ across versions
        return text


def code_mix(text: str, config: dict[str, Any]) -> str:
    """Apply the simple Roman Hinglish replacement map from config."""
    replacements = get(config, "hinglish.replacements", {}) or {}
    result = text
    for source, target in replacements.items():
        result = re.sub(
            rf"\b{re.escape(str(source))}\b",
            str(target),
            result,
            flags=re.IGNORECASE,
        )
    return re.sub(r"\s{2,}", " ", result).strip()


def _batched(items: list[str], size: int) -> Iterable[list[str]]:
    for index in range(0, len(items), size):
        yield items[index : index + size]


def translate_batch(sentences: list[str], config: dict[str, Any]) -> list[str]:
    """Translate English sentences to Hindi Devanagari with IndicTrans2.

    Uses IndicTransToolkit for preprocessing when available. On Windows the
    toolkit's C extension often cannot be built, so fall back to the tokenizer
    shipped with the model itself.
    """
    model_name = str(
        get(config, "translation.model", "ai4bharat/indictrans2-en-indic-dist-200M")
    )
    src_lang = str(get(config, "translation.src_lang", "eng_Latn"))
    tgt_lang = str(get(config, "translation.tgt_lang", "hin_Deva"))
    batch_size = max(1, int(get(config, "translation.batch_size", 8)))

    from transformers import AutoTokenizer

    backend = str(get(config, "translation.backend", "onnx")).lower()
    requested_device = str(get(config, "translation.device", "NPU"))
    ov_device = "CPU"
    try:
        from anidub.utils.device import resolve_ov_device
        ov_device = resolve_ov_device(requested_device)
    except Exception:
        ov_device = "CPU"

    use_ov = backend in {"openvino", "ov", "npu"} or (backend == "onnx" and ov_device in {"NPU", "GPU"})
    model = None
    tokenizer = None
    processor = None

    with model_download("Translation model (IndicTrans2)", model_name, f"~1 GB, device={ov_device if use_ov else 'CPU'}"):
        try:
            try:
                from IndicTransToolkit import IndicProcessor, IndicTransTokenizer  # type: ignore[import-not-found]
            except ImportError:
                from indictranstoolkit import IndicProcessor, IndicTransTokenizer  # type: ignore[import-not-found,no-redef]
            tokenizer = IndicTransTokenizer(direction="en-indic")
            processor = IndicProcessor(inference=True)
        except Exception:  # noqa: BLE001 - toolkit is optional on Windows
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        if use_ov:
            try:
                from optimum.intel.openvino import OVModelForSeq2SeqLM  # type: ignore[import-not-found]
                model = OVModelForSeq2SeqLM.from_pretrained(model_name, export=True, device=ov_device)
            except Exception:
                use_ov = False
        if model is None:
            from transformers import AutoModelForSeq2SeqLM
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)

    translated: list[str] = []
    for chunk in _batched(sentences, batch_size):
        prepared = (
            processor.preprocess_batch(chunk, src_lang=src_lang, tgt_lang=tgt_lang)
            if processor is not None
            else chunk
        )
        try:
            inputs = tokenizer(
                prepared,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
        except TypeError:
            inputs = tokenizer(
                prepared,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
        generated = model.generate(**inputs, num_beams=5, max_length=256)
        decoded = tokenizer.batch_decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        if processor is not None:
            decoded = processor.postprocess_batch(decoded, lang=tgt_lang)
        translated.extend(decoded)
    return translated


DEFAULT_FALLBACK_MODEL = "facebook/nllb-200-distilled-600M"


def translate_with_nllb(
    sentences: list[str],
    config: dict[str, Any],
    model_name: str | None = None,
) -> list[str]:
    """Translate with Meta's non-gated NLLB model as a fallback."""
    name = model_name or str(get(config, "translation.fallback_model", DEFAULT_FALLBACK_MODEL))
    tgt_lang = str(get(config, "translation.nllb_tgt_lang", "hin_Deva"))
    batch_size = max(1, int(get(config, "translation.batch_size", 8)))

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    requested_device = str(get(config, "translation.device", "NPU"))
    backend = str(get(config, "translation.backend", "onnx")).lower()
    ov_device = "CPU"
    try:
        from anidub.utils.device import resolve_ov_device
        ov_device = resolve_ov_device(requested_device)
    except Exception:
        ov_device = "CPU"
    use_ov = backend in {"openvino", "ov", "npu"} or (backend == "onnx" and ov_device in {"NPU", "GPU"})

    with model_download("Fallback translation model (NLLB)", name, f"~2.4 GB, device={ov_device if use_ov else 'CPU'}"):
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = None
        if use_ov:
            try:
                from optimum.intel.openvino import OVModelForSeq2SeqLM  # type: ignore[import-not-found]
                model = OVModelForSeq2SeqLM.from_pretrained(name, export=True, device=ov_device)
            except Exception:
                model = None
        if model is None:
            model = AutoModelForSeq2SeqLM.from_pretrained(name)
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)

    translated: list[str] = []
    for chunk in _batched(sentences, batch_size):
        inputs = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True)
        generated = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            num_beams=5,
            max_length=256,
        )
        translated.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return translated


def load_translation_cache(path: str | Path, lines: list[Line]) -> TranslationResult:
    """Apply a cached ``lines.hinglish.json`` payload to fresh English lines."""
    data = read_json(path)
    cached = {int(item["id"]): item for item in data.get("lines", [])}
    for line in lines:
        item = cached.get(line.id)
        if item is None:
            continue
        line.text_hi_dev = item.get("text_hi_dev")
        line.text_hi_roman = item.get("text_hi_roman")
    return TranslationResult(
        lines=lines,
        backend=str(data.get("backend", "cache")),
        warnings=list(data.get("warnings") or []),
    )


def translate_lines(
    lines: list[Line],
    config: dict[str, Any],
    *,
    glossary: dict[str, str] | None = None,
) -> TranslationResult:
    """Translate every line to Hindi, keeping the original timings.

    Devanagari is always stored. Roman Hinglish is only generated when
    ``output.write_roman`` is enabled; the default path skips transliteration
    because the voice model consumes Devanagari directly.
    """
    warnings: list[str] = []
    backend = str(get(config, "translation.backend", "onnx"))
    write_roman = bool(get(config, "output.write_roman", False))
    glossary = glossary if glossary is not None else load_glossary(config)

    hindi: list[str | None] = [None] * len(lines)
    if backend != "none":
        sources = [apply_glossary(line.text_en, glossary) for line in lines]
        try:
            hindi = translate_batch(sources, config)
        except Exception as exc:  # noqa: BLE001 - translation must not block the pipeline
            warnings.append(f"IndicTrans2 translation unavailable: {exc}")
            fallback_model = str(
                get(config, "translation.fallback_model", DEFAULT_FALLBACK_MODEL)
            )
            if fallback_model:
                try:
                    hindi = translate_with_nllb(sources, config, fallback_model)
                    warnings.append(f"Used fallback translation model: {fallback_model}")
                except Exception as fallback_exc:  # noqa: BLE001
                    warnings.append(
                        f"Fallback translation failed ({fallback_exc}); "
                        "subtitles use English text."
                    )
                    hindi = [None] * len(lines)
            else:
                warnings.append("Subtitles use English text.")
    else:
        warnings.append("Translation disabled; subtitles use English text.")

    romanizer = str(get(config, "hinglish.romanizer", "indic_transliteration"))
    for line, devanagari in zip(lines, hindi):
        if not write_roman:
            line.text_hi_roman = None
        if devanagari:
            line.text_hi_dev = devanagari
            if write_roman:
                line.text_hi_roman = code_mix(
                    romanize_devanagari(devanagari, romanizer), config
                )
        else:
            line.meta["translation_fallback"] = "english"
            if write_roman:
                line.text_hi_roman = code_mix(line.text_en, config)

    return TranslationResult(lines=lines, backend=backend, warnings=warnings)
