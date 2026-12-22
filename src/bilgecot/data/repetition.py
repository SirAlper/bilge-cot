"""Repetition detection for long-CoT reasoning traces (Faz 4)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

_TOKEN_RE = re.compile(r"\S+")
_PARA_SPLIT_RE = re.compile(r"\n\s*\n+")


def ngram_repeat_ratio(text: str, *, n: int = 4) -> float:
    """Return fraction of total word n-grams that are duplicates (`1 - unique / total`)."""
    if not text or n <= 0:
        return 0.0
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    if len(tokens) < n:
        return 0.0
    total = len(tokens) - n + 1
    seen = {tuple(tokens[i : i + n]) for i in range(total)}
    return float(1.0 - (len(seen) / total))


def max_paragraph_repeat_count(text: str, *, min_chars: int = 40) -> int:
    """Return max repetition count among normalized paragraphs of length >= `min_chars`."""
    if not text:
        return 0
    counts: Counter[str] = Counter()
    for raw_para in _PARA_SPLIT_RE.split(text):
        norm = re.sub(r"\s+", " ", raw_para).strip()
        if len(norm) >= min_chars:
            counts[norm] += 1
    return max(counts.values()) if counts else 0


def check_repetition(
    text: str,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check 4-gram repeat ratio and repeated paragraph count against config thresholds."""
    rcfg = cfg or {}
    n = int(rcfg.get("ngram_size", 4))
    max_ratio = float(rcfg.get("max_ngram_repeat_ratio", 0.30))
    min_para_chars = int(rcfg.get("min_paragraph_chars", 40))
    max_para_repeats = int(rcfg.get("max_paragraph_repeats", 3))

    ratio = ngram_repeat_ratio(text, n=n)
    para_rep = max_paragraph_repeat_count(text, min_chars=min_para_chars)

    if ratio > max_ratio:
        return {
            "passed": False,
            "ngram_repeat_ratio": round(ratio, 5),
            "max_paragraph_repeats": para_rep,
            "reason": "repetition_ngram",
        }
    if para_rep >= max_para_repeats:
        return {
            "passed": False,
            "ngram_repeat_ratio": round(ratio, 5),
            "max_paragraph_repeats": para_rep,
            "reason": "repetition_paragraph",
        }
    return {
        "passed": True,
        "ngram_repeat_ratio": round(ratio, 5),
        "max_paragraph_repeats": para_rep,
        "reason": None,
    }
