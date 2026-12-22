"""Faz 4 trace-level filtering pipeline (deterministic, config-driven, multiprocessing-safe).

Filter order (cheap -> expensive; records first rejecting reason + all computed metrics):
1. format        : empty reasoning/final_answer OR forbidden tags (<think>, </think>, <|im_start|>, <|im_end|>)
2. length        : full rendered ChatML tokens > profile max_total_tokens (4096 free / 16384 full)
3. short_think   : think_tokens < min_think_tokens (64)
4. repetition    : 4-gram repeat ratio > 0.30 OR >=40-char paragraph repeated >=3 times
5. wrong_answer  : extract_answer(final_answer) vs gold via compare_answers (ignores trace['verified'])
6. consistency   : three-state consistent / unknown / contradiction (rejects ONLY contradiction)
7. eval_ngram13  : 13-gram overlap of reasoning+final_answer against data/eval/ (via decontam.py)
8. language      : Turkish sentence ratio < 0.95 (via lang.py v2_formula_filter)
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from bilgecot.answers import compare_answers, extract_answer
from bilgecot.chat_template import render_chat
from bilgecot.data.consistency import check_consistency
from bilgecot.data.decontam import extract_word_ngrams
from bilgecot.data.repetition import check_repetition
from bilgecot.lang import analyze_turkish_ratio

FILTER_ORDER: tuple[str, ...] = (
    "format",
    "foreign_script",
    "length",
    "short_think",
    "repetition",
    "wrong_answer",
    "consistency",
    "eval_ngram13",
    "language",
)

# CJK (Unified + Ext A), Hiragana, Katakana, Hangul (Syllables/Jamo/Compat), Cyrillic, Arabic
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af\u1100-\u11ff\u3130-\u318f\u0400-\u04ff\u0600-\u06ff\u0750-\u077f]"
)

# Per-process globals initialized once inside ProcessPoolExecutor workers (pickle-free speed)
_W_TOKENIZER: Any = None
_W_EVAL_NGRAMS: set[tuple[str, ...]] = set()
_W_CFG: dict[str, Any] = {}
_W_PROFILE: str = "free"
_W_WI_REL_TOL: float = 0.01


def load_filters_config(path: str | Path = "configs/filters.yaml") -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def assign_length_bucket(total_tokens: int, buckets_cfg: dict[str, Any]) -> str:
    short_max = int(buckets_cfg.get("short_max", 1000))
    medium_max = int(buckets_cfg.get("medium_max", 2500))
    long_max = int(buckets_cfg.get("long_max", 4096))
    if total_tokens < short_max:
        return "short"
    if total_tokens <= medium_max:
        return "medium"
    if total_tokens <= long_max:
        return "long"
    return "over_limit"


def validate_disjoint_question_ids(split_questions: dict[str, list[dict[str, Any]]]) -> None:
    """Raise ValueError if any question ID appears in more than one split."""
    seen: dict[str, str] = {}
    overlaps: list[str] = []
    for split_name, records in split_questions.items():
        for rec in records:
            qid = str(rec.get("id") or "")
            if not qid:
                continue
            prev = seen.get(qid)
            if prev is not None and prev != split_name:
                overlaps.append(f"{qid} ({prev} & {split_name})")
                if len(overlaps) >= 10:
                    break
            else:
                seen[qid] = split_name
        if len(overlaps) >= 10:
            break
    if overlaps:
        raise ValueError(
            "Question ID overlap detected across splits (must be disjoint): "
            + ", ".join(overlaps)
        )


def build_eval_ngram_set(
    eval_records: list[dict[str, Any]],
    *,
    ngram_size: int = 13,
    short_min_words: int = 6,
) -> set[tuple[str, ...]]:
    ngrams: set[tuple[str, ...]] = set()
    for er in eval_records:
        q = str(er.get("question") or "")
        ngrams.update(extract_word_ngrams(q, n=ngram_size, short_min_words=short_min_words))
    return ngrams


def _build_assistant_content(reasoning: str, final_answer: str) -> str:
    return f"<think>\n{reasoning.strip(chr(10))}\n</think>\n\n{final_answer.lstrip(chr(10))}"


def filter_single_trace(
    question_rec: dict[str, Any],
    trace: dict[str, Any],
    *,
    cfg: dict[str, Any],
    profile: str,
    webinstruct_rel_tol: float,
    tokenizer: Any,
    eval_ngrams: set[tuple[str, ...]],
) -> dict[str, Any]:
    """Evaluate one `(question, trace)` pair in strict cheap->expensive order."""
    qid = str(question_rec.get("id") or "")
    gen_id = str(trace.get("gen_id") or trace.get("gen_tag") or "gen0")
    trace_id = f"{qid}#{gen_id}"
    source = str(question_rec.get("source") or "unknown")
    domain = str(question_rec.get("domain") or "unknown")
    answer_type = question_rec.get("answer_type")
    gold = question_rec.get("gold")
    lic = question_rec.get("license")
    difficulty = question_rec.get("difficulty")
    easy = question_rec.get("easy")
    question_text = str(question_rec.get("question") or "")

    reasoning = str(trace.get("reasoning_content") or "")
    final_answer = str(trace.get("final_answer") or "")

    metrics: dict[str, Any] = {
        "id": trace_id,
        "question_id": qid,
        "source": source,
        "domain": domain,
        "answer_type": answer_type,
        "foreign_script_chars": None,
        "think_tokens": None,
        "answer_tokens": None,
        "total_tokens": None,
        "length_bucket": None,
        "ngram_repeat_ratio": None,
        "max_paragraph_repeats": None,
        "extracted_answer": None,
        "answer_match": None,
        "consistency": None,
        "tr_ratio": None,
        "non_tr_sentences": None,
    }

    def _reject(reason: str, detail: str | None = None) -> dict[str, Any]:
        return {
            "passed": False,
            "reject_reason": reason,
            "reject_detail": detail,
            "metrics": metrics,
            "reasoning_preview": reasoning[:250],
            "reasoning_tail": reasoning[-250:],
            "final_preview": final_answer[:250],
            "gold": gold,
            "record": None,
        }

    # 1. FORMAT: non-empty reasoning/final_answer and no forbidden special/think tags inside
    forbidden = tuple(cfg.get("format", {}).get("forbidden_tokens") or ("<think>", "</think>", "<|im_start|>", "<|im_end|>"))
    if not reasoning.strip() or not final_answer.strip():
        return _reject("format", "empty_reasoning_or_answer")
    for tok_str in forbidden:
        if tok_str in reasoning or tok_str in final_answer:
            return _reject("format", f"forbidden_token:{tok_str}")

    # 1b. FOREIGN SCRIPT (CJK, Hiragana/Katakana, Hangul, Cyrillic, Arabic; Greek/math symbols free)
    max_fs = int((cfg.get("language") or {}).get("max_foreign_script_chars", 0))
    fs_matches = _FOREIGN_SCRIPT_RE.findall(reasoning + "\n" + final_answer)
    metrics["foreign_script_chars"] = len(fs_matches)
    if len(fs_matches) > max_fs:
        sample = "".join(fs_matches[:10])
        return _reject("foreign_script", f"count={len(fs_matches)},sample={sample!r}")

    # 2. LENGTH: render full ChatML conversation (NO system_prompt!) and tokenize
    asst_content = _build_assistant_content(reasoning, final_answer)
    messages = [
        {"role": "user", "content": question_text},
        {"role": "assistant", "content": asst_content},
    ]
    rendered = render_chat(messages, enable_thinking=True, add_generation_prompt=False)
    total_tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
    think_tokens = len(tokenizer.encode(reasoning.strip("\n"), add_special_tokens=False))
    answer_tokens = len(tokenizer.encode(final_answer.lstrip("\n"), add_special_tokens=False))

    prof_cfg = cfg["profiles"][profile]
    max_total_tokens = int(prof_cfg["max_total_tokens"])
    bucket = assign_length_bucket(total_tokens, prof_cfg["buckets"])

    metrics["think_tokens"] = think_tokens
    metrics["answer_tokens"] = answer_tokens
    metrics["total_tokens"] = total_tokens
    metrics["length_bucket"] = bucket

    if total_tokens > max_total_tokens:
        return _reject("length", f"{total_tokens}>{max_total_tokens}")

    # 3. SHORT THINK
    min_think = int(cfg.get("short_think", {}).get("min_think_tokens", 64))
    if think_tokens < min_think:
        return _reject("short_think", f"{think_tokens}<{min_think}")

    # 4. REPETITION
    rep_res = check_repetition(reasoning, cfg.get("repetition") or {})
    metrics["ngram_repeat_ratio"] = rep_res["ngram_repeat_ratio"]
    metrics["max_paragraph_repeats"] = rep_res["max_paragraph_repeats"]
    if not rep_res["passed"]:
        return _reject("repetition", str(rep_res["reason"]))

    # 5. WRONG ANSWER (ignore source verified flag; re-verify with answers.py)
    extracted = extract_answer(final_answer, answer_type=answer_type)
    metrics["extracted_answer"] = extracted
    is_match = bool(
        extracted is not None
        and gold is not None
        and compare_answers(
            extracted,
            str(gold),
            answer_type=answer_type,
            source=source,
            rel_tol=webinstruct_rel_tol,
        )
    )
    metrics["answer_match"] = is_match
    if not is_match:
        return _reject("wrong_answer", f"pred={extracted!r},gold={gold!r}")

    # 6. CONSISTENCY (three-state: reject ONLY contradiction)
    tail_chars = int(cfg.get("consistency", {}).get("tail_chars", 1500))
    cons_res = check_consistency(
        reasoning,
        extracted,
        answer_type=answer_type,
        source=source,
        rel_tol=webinstruct_rel_tol,
        tail_chars=tail_chars,
    )
    consistency_status = str(cons_res["status"])
    metrics["consistency"] = consistency_status
    if consistency_status == "contradiction":
        return _reject("consistency", f"think={cons_res['explicit_think_answer']!r},final={extracted!r}")

    # 7. 13-GRAM EVAL OVERLAP in reasoning + final answer (reusing decontam.py)
    dcfg = cfg.get("decontam") or {}
    ngram_size = int(dcfg.get("ngram_size", 13))
    short_min_words = int(dcfg.get("short_question_min_words", 6))
    if eval_ngrams:
        trace_ngrams = extract_word_ngrams(
            reasoning + "\n" + final_answer,
            n=ngram_size,
            short_min_words=short_min_words,
        )
        if any(ng in eval_ngrams for ng in trace_ngrams):
            return _reject("eval_ngram13", "eval_13gram_overlap")

    # 8. LANGUAGE (Turkish sentence ratio via lang.py)
    lcfg = cfg.get("language") or {}
    min_tr_ratio = float(lcfg.get("min_tr_ratio", 0.95))
    min_alpha_chars = int(lcfg.get("min_alpha_chars", 8))
    lang_res = analyze_turkish_ratio(
        reasoning + "\n" + final_answer,
        min_alpha_chars=min_alpha_chars,
    )
    tr_r = float(lang_res["tr_ratio"])
    metrics["tr_ratio"] = round(tr_r, 5)
    metrics["non_tr_sentences"] = lang_res["non_tr_sentences"][:3]
    if tr_r < min_tr_ratio:
        return _reject("language", f"tr_ratio={tr_r:.4f}<{min_tr_ratio}")

    sft_record = {
        "id": trace_id,
        "question_id": qid,
        "messages": messages,
        "think_tokens": think_tokens,
        "answer_tokens": answer_tokens,
        "total_tokens": total_tokens,
        "length_bucket": bucket,
        "tr_ratio": round(tr_r, 5),
        "consistency": consistency_status,
        "domain": domain,
        "answer_type": answer_type,
        "difficulty": difficulty,
        "easy": easy,
        "source": source,
        "license": lic,
    }
    return {
        "passed": True,
        "reject_reason": None,
        "reject_detail": None,
        "metrics": metrics,
        "record": sft_record,
    }


def _init_worker(
    cfg: dict[str, Any],
    profile: str,
    webinstruct_rel_tol: float,
    eval_ngrams: set[tuple[str, ...]],
) -> None:
    global _W_TOKENIZER, _W_EVAL_NGRAMS, _W_CFG, _W_PROFILE, _W_WI_REL_TOL
    from transformers import AutoTokenizer

    _W_CFG = cfg
    _W_PROFILE = profile
    _W_WI_REL_TOL = webinstruct_rel_tol
    _W_EVAL_NGRAMS = eval_ngrams
    _W_TOKENIZER = AutoTokenizer.from_pretrained(cfg["tokenizer_dir"])


def _worker_eval(task: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    q_rec, tr = task
    return filter_single_trace(
        q_rec,
        tr,
        cfg=_W_CFG,
        profile=_W_PROFILE,
        webinstruct_rel_tol=_W_WI_REL_TOL,
        tokenizer=_W_TOKENIZER,
        eval_ngrams=_W_EVAL_NGRAMS,
    )


def _flatten_tasks(
    questions: list[dict[str, Any]],
    *,
    limit: int | None = None,
    seed: int = 0,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    tasks: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    for q in questions:
        qid = str(q.get("id") or "")
        src = str(q.get("source") or "unknown")
        q_meta = {k: v for k, v in q.items() if k != "traces"}
        for idx, tr in enumerate(q.get("traces") or []):
            gen_id = str(tr.get("gen_id") or tr.get("gen_tag") or f"gen{idx}")
            tr_copy = dict(tr)
            if not tr_copy.get("gen_id"):
                tr_copy["gen_id"] = gen_id
            tasks.append((f"{qid}#{gen_id}", src, q_meta, tr_copy))
    tasks.sort(key=lambda item: item[0])
    if limit is not None and 0 <= limit < len(tasks):
        rng = random.Random(seed)
        strata: dict[str, list[tuple[str, str, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for item in tasks:
            strata[item[1]].append(item)
        total = len(tasks)
        chosen: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
        remainders: list[tuple[float, str]] = []
        used = 0
        alloc: dict[str, int] = {}
        for src in sorted(strata.keys()):
            exact = limit * (len(strata[src]) / total)
            base = int(exact)
            alloc[src] = base
            used += base
            remainders.append((exact - base, src))
        for _, src in sorted(remainders, key=lambda x: (-x[0], x[1])):
            if used >= limit:
                break
            if alloc[src] < len(strata[src]):
                alloc[src] += 1
                used += 1
        for src in sorted(strata.keys()):
            k = alloc[src]
            if k > 0:
                chosen.extend(rng.sample(strata[src], k=k))
        chosen.sort(key=lambda item: item[0])
        tasks = chosen
    return [(q_meta, tr_copy) for _, _, q_meta, tr_copy in tasks]


def _histogram(values: list[float], bins: list[float]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        label = f"[{lo:g}, {hi:g})"
        hist[label] = 0
    for v in values:
        placed = False
        for lo, hi in zip(bins[:-1], bins[1:], strict=True):
            if lo <= v < hi or (hi == bins[-1] and v == hi):
                hist[f"[{lo:g}, {hi:g})"] += 1
                placed = True
                break
        if not placed:
            hist[f">={bins[-1]:g}"] = hist.get(f">={bins[-1]:g}", 0) + 1
    return hist


def summarize_filter_results(
    kept_records: list[dict[str, Any]],
    rejected_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute filter funnel, per-source stats, buckets, histograms, consistency, and over-4096 ratio."""
    filter_counts: Counter[str] = Counter({k: 0 for k in FILTER_ORDER})
    by_source_total: Counter[str] = Counter()
    by_source_kept: Counter[str] = Counter()
    by_source_questions_in: dict[str, set[str]] = defaultdict(set)
    by_source_questions_kept: dict[str, set[str]] = defaultdict(set)
    by_source_filter: dict[str, Counter[str]] = defaultdict(Counter)
    bucket_counts: Counter[str] = Counter()
    consistency_counts: Counter[str] = Counter()
    kept_lengths: list[float] = []
    kept_tr_ratios: list[float] = []
    all_total_tokens_count = 0
    over_4096_count = 0

    for rec in kept_records:
        src = str(rec["source"])
        by_source_total[src] += 1
        by_source_kept[src] += 1
        by_source_questions_in[src].add(str(rec["question_id"]))
        by_source_questions_kept[src].add(str(rec["question_id"]))
        bucket_counts[str(rec["length_bucket"])] += 1
        consistency_counts[str(rec["consistency"])] += 1
        tt = int(rec["total_tokens"])
        kept_lengths.append(float(tt))
        kept_tr_ratios.append(float(rec["tr_ratio"]))
        all_total_tokens_count += 1
        if tt > 4096:
            over_4096_count += 1

    for rej in rejected_records:
        m = rej["metrics"]
        src = str(m["source"])
        reason = str(rej["reject_reason"])
        filter_counts[reason] += 1
        by_source_total[src] += 1
        by_source_questions_in[src].add(str(m["question_id"]))
        by_source_filter[src][reason] += 1
        if m.get("total_tokens") is not None:
            all_total_tokens_count += 1
            if int(m["total_tokens"]) > 4096:
                over_4096_count += 1

    total_in = len(kept_records) + len(rejected_records)
    per_source: dict[str, dict[str, Any]] = {}
    for src in sorted(by_source_total.keys()):
        tin = by_source_total[src]
        tkept = by_source_kept[src]
        per_source[src] = {
            "traces_in": tin,
            "traces_kept": tkept,
            "keep_rate": round((tkept / tin) if tin else 0.0, 5),
            "questions_in": len(by_source_questions_in[src]),
            "questions_kept": len(by_source_questions_kept[src]),
            "rejected_by_filter": {k: int(by_source_filter[src].get(k, 0)) for k in FILTER_ORDER},
        }

    return {
        "traces_in": total_in,
        "traces_kept": len(kept_records),
        "traces_rejected": len(rejected_records),
        "keep_rate": round((len(kept_records) / total_in) if total_in else 0.0, 5),
        "questions_in": sum(len(s) for s in by_source_questions_in.values()),
        "questions_kept": sum(len(s) for s in by_source_questions_kept.values()),
        "filter_counts": {k: int(filter_counts.get(k, 0)) for k in FILTER_ORDER},
        "per_source": per_source,
        "length_buckets": dict(sorted(bucket_counts.items())),
        "consistency_counts": dict(sorted(consistency_counts.items())),
        "length_histogram": _histogram(kept_lengths, [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4096, 8192, 16384]),
        "tr_ratio_histogram": _histogram(kept_tr_ratios, [0.95, 0.96, 0.97, 0.98, 0.99, 1.0]),
        "over_4096_count": over_4096_count,
        "over_4096_measured": all_total_tokens_count,
        "over_4096_rate": round((over_4096_count / all_total_tokens_count) if all_total_tokens_count else 0.0, 5),
    }


def run_filter_pipeline(
    questions: list[dict[str, Any]],
    *,
    cfg: dict[str, Any],
    profile: str | None = None,
    webinstruct_rel_tol: float = 0.01,
    eval_records: list[dict[str, Any]] | None = None,
    workers: int | None = None,
    limit: int | None = None,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic trace filtering across `questions` and return `(kept, rejected, stats)`."""
    eff_profile = profile or str(cfg.get("profile", "free"))
    eff_workers = int(workers if workers is not None else cfg.get("workers", 4))
    eff_seed = int(seed if seed is not None else cfg.get("seed", 0))
    dcfg = cfg.get("decontam") or {}
    eval_ngrams = build_eval_ngram_set(
        eval_records or [],
        ngram_size=int(dcfg.get("ngram_size", 13)),
        short_min_words=int(dcfg.get("short_question_min_words", 6)),
    )
    tasks = _flatten_tasks(questions, limit=limit, seed=eff_seed)
    if not tasks:
        return [], [], summarize_filter_results([], [])

    if eff_workers <= 1 or len(tasks) < 16:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["tokenizer_dir"])
        results = [
            filter_single_trace(
                q_meta,
                tr,
                cfg=cfg,
                profile=eff_profile,
                webinstruct_rel_tol=webinstruct_rel_tol,
                tokenizer=tok,
                eval_ngrams=eval_ngrams,
            )
            for q_meta, tr in tasks
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            initializer=_init_worker,
            initargs=(cfg, eff_profile, webinstruct_rel_tol, eval_ngrams),
        ) as ex:
            results = list(ex.map(_worker_eval, tasks, chunksize=max(1, len(tasks) // (eff_workers * 4))))

    kept = [r["record"] for r in results if r["passed"] and r["record"] is not None]
    rejected = [r for r in results if not r["passed"]]
    kept.sort(key=lambda r: str(r["id"]))
    rejected.sort(key=lambda r: str(r["metrics"]["id"]))
    stats = summarize_filter_results(kept, rejected)
    return kept, rejected, stats


def render_filter_report_md(
    *,
    split_summaries: dict[str, dict[str, Any]],
    profile: str,
    git_hash: str,
    seed: int,
    lang_metric_version: str,
    webinstruct_rel_tol: float,
) -> str:
    """Render `reports/filter_report.md` with per-split/source funnels, buckets, histograms, and lang note."""
    lines: list[str] = [
        "# Faz 4: Cevap (Düşünce) Filtreleme Raporu (`reports/filter_report.md`)",
        "",
        f"- **Git hash:** `{git_hash}` · **Seed:** `{seed}` · **Profil:** `{profile}` · **`webinstruct_rel_tol`:** `{webinstruct_rel_tol}`",
        f"- **`lang.py` metrik sürümü:** `{lang_metric_version}` *(Not: Formül satırı eleme kuralı Faz 4'te eklendi; `reports/baseline.md` yeniden üretilmedi, oradaki TR oranı metrik sürümü v1 ile ölçülmüştür.)*",
        "",
    ]

    for split_name, sm in split_summaries.items():
        lines.extend(
            [
                f"## Bölüm: `{split_name}`",
                "",
                f"- **İz:** `{sm['traces_in']:,}` → **`{sm['traces_kept']:,}`** (`%{100.0 * sm['keep_rate']:.2f}`) · **Soru:** `{sm['questions_in']:,}` → **`{sm['questions_kept']:,}`**",
                f"- **4096 token üstü oran:** `{sm['over_4096_count']:,}` / `{sm['over_4096_measured']:,}` (`%{100.0 * sm['over_4096_rate']:.2f}`)",
                "",
                "### Filtre Bazında Elenen İzler",
                "",
                "| Filtre | Elenen İz |",
                "|---|---:|",
            ]
        )
        for fk in FILTER_ORDER:
            lines.append(f"| `{fk}` | {int(sm['filter_counts'].get(fk, 0)):,} |")
        lines.extend(
            [
                "",
                "### Kaynak Bazında Kalan / Elenen",
                "",
                "| Kaynak | Giren İz | Kalan İz | Oran | Giren Soru | Kalan Soru |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for src, pst in sm["per_source"].items():
            lines.append(
                f"| `{src}` | {pst['traces_in']:,} | {pst['traces_kept']:,} | "
                f"{100.0 * pst['keep_rate']:.2f}% | {pst['questions_in']:,} | {pst['questions_kept']:,} |"
            )
        lines.extend(
            [
                "",
                "### Uzunluk Kovaları ve Tutarlılık Dağılımı",
                "",
                f"- **Uzunluk kovaları:** `{json.dumps(sm['length_buckets'], ensure_ascii=False)}`",
                f"- **Tutarlılık (`consistency`):** `{json.dumps(sm['consistency_counts'], ensure_ascii=False)}`",
                f"- **Uzunluk histogramı (kalan):** `{json.dumps(sm['length_histogram'], ensure_ascii=False)}`",
                f"- **TR oranı histogramı (kalan):** `{json.dumps(sm['tr_ratio_histogram'], ensure_ascii=False)}`",
                "",
            ]
        )
    return "\n".join(lines)


def write_rejected_jsonl(path: Path, rejected: list[dict[str, Any]]) -> None:
    """Write metadata-only rejected trace records (NO question/reasoning/answer text)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in sorted(rejected, key=lambda r: str(r["metrics"]["id"])):
            m = item["metrics"]
            row = {
                "id": m["id"],
                "question_id": m["question_id"],
                "source": m["source"],
                "domain": m["domain"],
                "reject_reason": item["reject_reason"],
                "reject_detail": item.get("reject_detail"),
                "metrics": m,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_rejected_samples_md(
    path: Path,
    rejected: list[dict[str, Any]],
    *,
    per_reason: int = 10,
    seed: int = 0,
) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rejected:
        grouped[str(r["reject_reason"])].append(r)

    rng = random.Random(seed)
    lines = [f"# Faz 4 Reddedilen İz Örnekleri (seed={seed})", ""]
    for reason in FILTER_ORDER:
        pool = sorted(grouped.get(reason, []), key=lambda x: str(x["metrics"]["id"]))
        items = rng.sample(pool, k=min(per_reason, len(pool))) if pool else []
        items.sort(key=lambda x: str(x["metrics"]["id"]))
        lines.extend([f"## `{reason}` (gösterilen: {len(items)} / toplam: {len(pool)})", ""])
        for i, item in enumerate(items, start=1):
            m = item["metrics"]
            tail_txt = str(item.get("reasoning_tail", "")).replace("\n", " ")
            head_txt = str(item.get("reasoning_preview", "")).replace("\n", " ")
            lines.extend(
                [
                    f"### {i}. `{m['id']}` (`{m['source']}` · `{m['domain']}`)",
                    f"- **Detay:** `{item.get('reject_detail')}` · **Gold:** `{item.get('gold')}` · **total_tokens:** `{m.get('total_tokens')}` · **tr_ratio:** `{m.get('tr_ratio')}`",
                    f"- **Düşünce (son 250):** {tail_txt}" if reason == "consistency" else f"- **Düşünce başı:** {head_txt}",
                    f"- **Cevap başı:** {str(item.get('final_preview', '')).replace(chr(10), ' ')}",
                    "",
                ]
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_sample100_review_md(
    path: Path,
    kept_records: list[dict[str, Any]],
    *,
    n: int = 100,
    seed: int = 0,
) -> None:
    """Stratified random review sample by `(source, length_bucket)` with head+tail of thinking & final answer."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in sorted(kept_records, key=lambda r: str(r["id"])):
        strata[(str(rec["source"]), str(rec["length_bucket"]))].append(rec)

    total = len(kept_records)
    chosen: list[dict[str, Any]] = []
    if total > 0 and n > 0:
        target = min(n, total)
        remainders: list[tuple[float, tuple[str, str]]] = []
        used = 0
        alloc: dict[tuple[str, str], int] = {}
        for key in sorted(strata.keys()):
            exact = target * (len(strata[key]) / total)
            base = int(exact)
            alloc[key] = base
            used += base
            remainders.append((exact - base, key))
        for _, key in sorted(remainders, key=lambda x: (-x[0], x[1])):
            if used >= target:
                break
            if alloc[key] < len(strata[key]):
                alloc[key] += 1
                used += 1
        for key in sorted(strata.keys()):
            k = alloc[key]
            if k > 0:
                chosen.extend(rng.sample(strata[key], k=k))
        chosen.sort(key=lambda r: str(r["id"]))

    lines = [
        f"# Faz 4 Elle Kontrol Örneklemi ({len(chosen)} iz, seed={seed})",
        "",
        "Tabakalı örneklem: `source × length_bucket`. Her iz için Türkçe, doğruluk ve tutarlılık işaretle.",
        "",
    ]
    for i, rec in enumerate(chosen, start=1):
        asst = str(rec["messages"][1]["content"])
        if "</think>" in asst:
            think_part, final_part = asst.split("</think>", 1)
            think_part = think_part.removeprefix("<think>").strip()
            final_part = final_part.strip()
        else:
            think_part, final_part = "", asst.strip()
        t_head = think_part[:300].replace("\n", " ")
        t_tail = think_part[-300:].replace("\n", " ") if len(think_part) > 300 else ""
        lines.extend(
            [
                f"## {i}. `{rec['id']}` (`{rec['source']}` · `{rec['length_bucket']}` · `{rec['total_tokens']}` tok · TR=`{rec['tr_ratio']}` · `{rec['consistency']}`)",
                f"- **Soru:** {str(rec['messages'][0]['content']).replace(chr(10), ' ')[:400]}",
                f"- **Düşünce (baş):** {t_head}",
                f"- **Düşünce (son):** {t_tail}" if t_tail else "- **Düşünce (son):** _(kısa düşünce)_",
                f"- **Nihai cevap:** {final_part.replace(chr(10), ' ')[:500]}",
                "- [ ] İyi",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
