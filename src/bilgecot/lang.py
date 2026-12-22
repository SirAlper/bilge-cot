"""Sentence-level Turkish language ratio metric (shared by Faz 1 eval & Faz 4 filtering)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from lingua import Language, LanguageDetector, LanguageDetectorBuilder

# Relevant leak languages in multilingual LLM reasoning (excluding closely-related
# Turkic languages like Azerbaijani to avoid false negatives on short Turkish phrases).
_DETECTOR_LANGUAGES = (
    Language.TURKISH,
    Language.ENGLISH,
    Language.CHINESE,
    Language.ARABIC,
    Language.RUSSIAN,
    Language.GERMAN,
    Language.FRENCH,
    Language.SPANISH,
)

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_DISPLAY_LATEX_DOLLAR_RE = re.compile(r"\$\$[\s\S]*?\$\$")
_DISPLAY_LATEX_BRACKET_RE = re.compile(r"\\\[[\s\S]*?\\\]")
_INLINE_LATEX_DOLLAR_RE = re.compile(r"(?<!\\)\$[^$\n]+\$")
_INLINE_LATEX_PAREN_RE = re.compile(r"\\\([\s\S]*?\\\)")
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+(?:\{[^{}]*\})*")
_THINK_TAG_RE = re.compile(r"</?think>")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")

# Common Turkish diacritics or high-frequency math-prose words for short fragments
_TR_DIACRITICS_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_TR_SHORT_HINTS = {
    "cevap",
    "sonuç",
    "yanıt",
    "toplam",
    "tutar",
    "fiyat",
    "indirim",
    "adım",
    "olur",
    "eder",
    "bulunur",
    "kalır",
    "göre",
    "için",
    "ile",
    "olarak",
    "tl",
    "metre",
    "gün",
    "saat",
    "dakika",
}


@lru_cache(maxsize=1)
def _get_detector() -> LanguageDetector:
    return (
        LanguageDetectorBuilder.from_languages(*_DETECTOR_LANGUAGES)
        .with_preloaded_language_models()
        .build()
    )


def mask_non_prose(text: str) -> str:
    """Remove code blocks, LaTeX math, tags, and numeric/symbol expressions."""
    if not text:
        return ""
    s = _THINK_TAG_RE.sub(" ", text)
    s = _CODE_BLOCK_RE.sub(" ", s)
    s = _INLINE_CODE_RE.sub(" ", s)
    s = _DISPLAY_LATEX_DOLLAR_RE.sub(" ", s)
    s = _DISPLAY_LATEX_BRACKET_RE.sub(" ", s)
    s = _INLINE_LATEX_DOLLAR_RE.sub(" ", s)
    s = _INLINE_LATEX_PAREN_RE.sub(" ", s)
    s = _LATEX_CMD_RE.sub(" ", s)
    # Remove standalone equations/numbers/operators while preserving sentence punctuation
    s = re.sub(r"\b\d+(?:[.,:/]\d+)*%?\b", " ", s)
    s = re.sub(r"[=+*/^<>|~#@\\{}\[\]()_]+", " ", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


_NON_LATIN_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff\u0400-\u04ff\u0600-\u06ff]")
_MATH_FUNC_TOKEN_RE = re.compile(
    r"\b(?:sin|cos|tan|cot|log|ln|mod|lim|max|min)\d*\b",
    flags=re.IGNORECASE,
)


def _has_enough_real_words(sentence: str, min_real_words: int = 2, min_word_len: int = 3) -> bool:
    """Return False for formula-only lines (<2 real words >=3 letters after dropping math funcs & <=2-letter vars)."""
    stripped = _MATH_FUNC_TOKEN_RE.sub(" ", sentence)
    words = re.findall(r"[^\W\d_]+", stripped, flags=re.UNICODE)
    real_words = [w for w in words if len(w) >= min_word_len]
    return len(real_words) >= min_real_words


def _extract_prose_sentences(cleaned: str, min_alpha_chars: int = 8) -> list[str]:
    if not cleaned:
        return []
    sentences: list[str] = []
    for raw_part in _SENTENCE_SPLIT_RE.split(cleaned):
        part = raw_part.strip(" -:;,.")
        if not part:
            continue
        # CJK / Cyrillic / Arabic script is ALWAYS retained (always flagged as foreign)
        if _NON_LATIN_SCRIPT_RE.search(part):
            sentences.append(part)
            continue
        alpha_chars = re.findall(r"[^\W\d_]", part, flags=re.UNICODE)
        if len(alpha_chars) < min_alpha_chars:
            continue
        if not _has_enough_real_words(part):
            continue
        sentences.append(part)
    return sentences


def _is_turkish_sentence(sentence: str, detector: LanguageDetector) -> bool:
    # Fast check: CJK / Cyrillic / Arabic script is definitely non-Turkish
    if _NON_LATIN_SCRIPT_RE.search(sentence):
        return False

    detected = detector.detect_language_of(sentence)
    if detected == Language.TURKISH:
        return True

    # For very short Turkish math labels (<= 4 words) containing Turkish diacritics or hints,
    # lingua can be noisy; confirm with confidence values + Turkish lexical cues.
    words = re.findall(r"[^\W\d_]+", sentence.lower(), flags=re.UNICODE)
    if len(words) <= 4:
        has_tr_cue = bool(_TR_DIACRITICS_RE.search(sentence)) or any(
            w in _TR_SHORT_HINTS for w in words
        )
        if has_tr_cue:
            confs = {c.language: c.value for c in detector.compute_language_confidence_values(sentence)}
            if confs.get(Language.TURKISH, 0.0) >= 0.25:
                return True
    return False


def analyze_turkish_ratio(text: str, *, min_alpha_chars: int = 8) -> dict[str, Any]:
    """Compute Turkish sentence ratio and return sentence-level breakdown."""
    cleaned = mask_non_prose(text)
    sentences = _extract_prose_sentences(cleaned, min_alpha_chars=min_alpha_chars)
    if not sentences:
        return {
            "tr_ratio": 1.0,
            "tr_sentences": 0,
            "total_sentences": 0,
            "non_tr_sentences": [],
        }

    detector = _get_detector()
    tr_count = 0
    non_tr: list[str] = []
    for sent in sentences:
        if _is_turkish_sentence(sent, detector):
            tr_count += 1
        else:
            non_tr.append(sent)

    return {
        "tr_ratio": tr_count / len(sentences),
        "tr_sentences": tr_count,
        "total_sentences": len(sentences),
        "non_tr_sentences": non_tr,
    }


def turkish_ratio(text: str, *, min_alpha_chars: int = 8) -> float:
    """Return the fraction of prose sentences in `text` detected as Turkish."""
    return float(analyze_turkish_ratio(text, min_alpha_chars=min_alpha_chars)["tr_ratio"])
