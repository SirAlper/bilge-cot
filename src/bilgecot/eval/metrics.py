"""Evaluation metrics: accuracy, unbiased pass@k, think length, Turkish ratio, format errors."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any

from bilgecot.lang import turkish_ratio


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021): 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    if k > n:
        raise ValueError(f"k={k} cannot exceed n={n}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def extract_think_segment(text: str) -> tuple[str, bool]:
    """Extract the <think>...</think> text and return (think_text, unclosed_think)."""
    if not text:
        return "", False
    has_open = "<think>" in text
    has_close = "</think>" in text
    if has_open and has_close:
        after_open = text.split("<think>", 1)[1]
        think_body = after_open.split("</think>", 1)[0]
        return think_body.strip(), False
    if has_open and not has_close:
        return text.split("<think>", 1)[1].strip(), True
    if not has_open and has_close:
        # Generation prompt may have already injected "<think>\n"
        return text.split("</think>", 1)[0].strip(), False
    return "", False


def is_looping_generation(
    text: str,
    finish_reason: str | None,
    *,
    window: int = 3000,
    chunk_sizes: tuple[int, ...] = (60, 120, 200),
    min_repeats: int = 3,
) -> bool:
    """Detect degenerate repetition loops in length-truncated generations.

    Returns True iff `finish_reason == "length"` and in the last `window` chars
    the trailing 60-, 120-, or 200-char slice appears at least `min_repeats` times.
    """
    if finish_reason != "length" or not text:
        return False
    tail = text[-window:]
    for k in chunk_sizes:
        if len(tail) < k:
            continue
        suffix = tail[-k:]
        if not suffix.strip():
            continue
        if tail.count(suffix) >= min_repeats:
            return True
    return False


def _count_tokens(text: str, tokenizer: Any | None = None) -> int:
    if not text:
        return 0
    if tokenizer is not None:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            return len(ids)
        except Exception:
            pass
    return len(text.split())


def compute_eval_metrics(
    records: list[dict[str, Any]],
    *,
    k_values: tuple[int, ...] = (1,),
    tokenizer: Any | None = None,
    compute_tr_ratio: bool = True,
    expect_think_close: bool = False,
) -> dict[str, Any]:
    """Aggregate evaluation metrics across question records."""
    num_q = len(records)
    if num_q == 0:
        return {
            "num_questions": 0,
            "acc": 0.0,
            "pass@1": 0.0,
        }

    first_correct = 0
    all_sample_tokens: list[int] = []
    think_tokens: list[int] = []
    tr_ratios: list[float] = []

    total_samples = 0
    unclosed_think_count = 0
    unextractable_count = 0
    truncated_count = 0
    loop_count = 0

    pass_k_sums: dict[int, float] = {k: 0.0 for k in k_values}
    pass_k_counts: dict[int, int] = {k: 0 for k in k_values}

    by_category: dict[str, list[bool]] = defaultdict(list)
    by_steps: dict[str, list[bool]] = defaultdict(list)
    by_level: dict[str, list[bool]] = defaultdict(list)
    by_subject: dict[str, list[bool]] = defaultdict(list)

    for rec in records:
        samples = rec.get("samples") or []
        if not samples:
            continue
        n = len(samples)
        c = sum(1 for s in samples if s.get("correct"))
        is_first_ok = bool(samples[0].get("correct"))
        if is_first_ok:
            first_correct += 1

        if rec.get("category"):
            by_category[str(rec["category"])].append(is_first_ok)
        if rec.get("steps") is not None:
            by_steps[str(rec["steps"])].append(is_first_ok)
        if rec.get("level") is not None:
            by_level[str(rec["level"])].append(is_first_ok)
        if rec.get("subject"):
            by_subject[str(rec["subject"])].append(is_first_ok)

        for k in k_values:
            if n >= k:
                pass_k_sums[k] += unbiased_pass_at_k(n, c, k)
                pass_k_counts[k] += 1

        for s in samples:
            total_samples += 1
            text = str(s.get("text") or "")
            num_tok = s.get("num_tokens")
            if num_tok is None:
                num_tok = _count_tokens(text, tokenizer)
            all_sample_tokens.append(int(num_tok))

            think_body, unclosed = extract_think_segment(text)
            if expect_think_close and "</think>" not in text:
                unclosed = True
                if not think_body:
                    think_body = text
            if unclosed:
                unclosed_think_count += 1
            if think_body:
                think_tokens.append(_count_tokens(think_body, tokenizer))

            if s.get("pred") is None:
                unextractable_count += 1
            if s.get("finish_reason") == "length":
                truncated_count += 1
            if is_looping_generation(text, s.get("finish_reason")):
                loop_count += 1

            if compute_tr_ratio:
                tr_target = think_body if think_body else text
                tr_ratios.append(turkish_ratio(tr_target))

    result: dict[str, Any] = {
        "num_questions": num_q,
        "total_samples": total_samples,
        "acc": first_correct / num_q,
        "mean_response_tokens": (
            statistics.fmean(all_sample_tokens) if all_sample_tokens else 0.0
        ),
        "median_response_tokens": (
            float(statistics.median(all_sample_tokens)) if all_sample_tokens else 0.0
        ),
        "mean_think_tokens": (
            statistics.fmean(think_tokens) if think_tokens else 0.0
        ),
        "median_think_tokens": (
            float(statistics.median(think_tokens)) if think_tokens else 0.0
        ),
        "mean_tr_ratio": statistics.fmean(tr_ratios) if tr_ratios else None,
        "unclosed_think_rate": (
            unclosed_think_count / total_samples if total_samples else 0.0
        ),
        "unextractable_rate": (
            unextractable_count / total_samples if total_samples else 0.0
        ),
        "truncated_rate": (
            truncated_count / total_samples if total_samples else 0.0
        ),
        "loop_rate": (
            loop_count / total_samples if total_samples else 0.0
        ),
    }

    for k in k_values:
        if pass_k_counts[k] > 0:
            result[f"pass@{k}"] = pass_k_sums[k] / pass_k_counts[k]

    if by_category:
        result["by_category"] = {
            cat: {
                "n": len(vals),
                "correct": sum(1 for v in vals if v),
                "acc": sum(1 for v in vals if v) / len(vals),
            }
            for cat, vals in sorted(by_category.items())
        }
    if by_steps:
        result["by_steps"] = {
            step: {
                "n": len(vals),
                "correct": sum(1 for v in vals if v),
                "acc": sum(1 for v in vals if v) / len(vals),
            }
            for step, vals in sorted(by_steps.items())
        }
    if by_level:
        result["by_level"] = {
            lvl: {
                "n": len(vals),
                "correct": sum(1 for v in vals if v),
                "acc": sum(1 for v in vals if v) / len(vals),
            }
            for lvl, vals in sorted(by_level.items())
        }
    if by_subject:
        result["by_subject"] = {
            subj: {
                "n": len(vals),
                "correct": sum(1 for v in vals if v),
                "acc": sum(1 for v in vals if v) / len(vals),
            }
            for subj, vals in sorted(by_subject.items())
        }

    return result
