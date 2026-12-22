"""Faz 5 free-path subset construction (deterministic, stratified, strictly nested)."""

from __future__ import annotations

import bisect
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from bilgecot.chat_template import render_chat
from bilgecot.data.filter_pipeline import assign_length_bucket


def load_subsets_config(path: str | Path = "configs/subsets.yaml") -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def _tr_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def _tr_lower_1to1(text: str) -> str:
    """Lowercase Turkish text while guaranteeing exact 1-to-1 character index alignment."""
    out: list[str] = []
    for ch in text:
        if ch == "İ":
            out.append("i")
        elif ch == "I":
            out.append("ı")
        else:
            lo = ch.lower()
            out.append(lo if len(lo) == 1 else ch)
    return "".join(out)


def clean_question_instructions(
    records: list[dict[str, Any]],
    instruction_patterns: list[str],
    *,
    tokenizer: Any | None = None,
    tokenizer_dir: str = "models/bilge-9b-tokenizer-plain",
    bucket_cfg: dict[str, Any] | None = None,
    keep_cues: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Strip formatting-only `\\boxed{}` sentences from user questions without touching content rules.

    - Preserves original casing & math via 1-to-1 Turkish lowercase index matching.
    - Recomputes `total_tokens` & `length_bucket` via Bilge tokenizer + `render_chat` for changed rows.
    - Tags every returned record copy with `question_cleaned: True | False`.
    - Raises ValueError if cleaning leaves a question empty.
    """
    compiled = [re.compile(_tr_lower_1to1(str(p))) for p in (instruction_patterns or ())]
    cues = tuple(_tr_lower(str(c)) for c in (keep_cues or ()))
    b_cfg = dict(bucket_cfg or {"short_max": 1000, "medium_max": 2500, "long_max": 4096})

    removed_sentences: Counter[str] = Counter()
    cleaned_count = 0
    out_records: list[dict[str, Any]] = []
    tok = tokenizer

    for rec in records:
        msgs = rec.get("messages") or []
        orig_q = str(msgs[0].get("content") or "") if msgs else ""
        if not orig_q or not compiled or "boxed" not in orig_q.lower():
            copy = dict(rec)
            copy["question_cleaned"] = False
            out_records.append(copy)
            continue

        # Collect non-overlapping spans matching instruction patterns (skipping keep_cues)
        low_q = _tr_lower_1to1(orig_q)
        spans: list[tuple[int, int]] = []
        for pat in compiled:
            for m in pat.finditer(low_q):
                s_idx, e_idx = m.start(), m.end()
                snippet = orig_q[s_idx:e_idx].strip()
                if not snippet:
                    continue
                low_snip = _tr_lower(snippet)
                if cues and any(cue in low_snip for cue in cues):
                    continue
                spans.append((s_idx, e_idx))

        if not spans:
            copy = dict(rec)
            copy["question_cleaned"] = False
            out_records.append(copy)
            continue

        # Merge overlapping spans and reconstruct text preserving original characters
        spans.sort()
        merged: list[tuple[int, int]] = []
        for s_idx, e_idx in spans:
            if merged and s_idx <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e_idx))
            else:
                merged.append((s_idx, e_idx))

        pieces: list[str] = []
        cursor = 0
        for s_idx, e_idx in merged:
            pieces.append(orig_q[cursor:s_idx])
            snip = orig_q[s_idx:e_idx].strip()
            if snip:
                removed_sentences[snip] += 1
            pieces.append(" ")
            cursor = e_idx
        pieces.append(orig_q[cursor:])

        new_q = "".join(pieces)
        # Collapse extra spaces & blank lines left by removed sentences
        new_q = re.sub(r"[ \t]{2,}", " ", new_q)
        new_q = re.sub(r"[ \t]+\n", "\n", new_q)
        new_q = re.sub(r"\n[ \t]+", "\n", new_q)
        new_q = re.sub(r"\n{3,}", "\n\n", new_q).strip()

        if not new_q:
            raise ValueError(
                f"Question became empty after instruction cleaning (id={rec.get('id')!r}, orig={orig_q!r})."
            )

        if new_q == orig_q:
            copy = dict(rec)
            copy["question_cleaned"] = False
            out_records.append(copy)
            continue

        if tok is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_dir)

        new_msgs = [{"role": "user", "content": new_q}] + list(msgs[1:])
        rendered = render_chat(new_msgs, enable_thinking=True, add_generation_prompt=False)
        new_total_tokens = len(tok.encode(rendered, add_special_tokens=False))
        new_bucket = assign_length_bucket(new_total_tokens, b_cfg)

        copy = dict(rec)
        copy["messages"] = new_msgs
        copy["total_tokens"] = new_total_tokens
        copy["length_bucket"] = new_bucket
        copy["question_cleaned"] = True
        cleaned_count += 1
        out_records.append(copy)

    return out_records, {
        "input": len(records),
        "cleaned_count": cleaned_count,
        "removed_sentences": removed_sentences,
    }


def _after_think(assistant_content: str) -> str:
    if "</think>" in assistant_content:
        return assistant_content.split("</think>", 1)[1]
    return assistant_content


def _compile_incomplete_rules(inc_cfg: dict[str, Any] | None) -> dict[str, Any] | None:
    if not inc_cfg or not inc_cfg.get("enabled", True):
        return None
    return {
        "min_chars": int(inc_cfg.get("min_chars", 25)),
        "short_exempt_chars": tuple(str(c) for c in (inc_cfg.get("short_exempt_chars") or ("?", "$", "\\"))),
        "trailing_chars": tuple(str(c) for c in (inc_cfg.get("trailing_incomplete_chars") or (":", ","))),
        "choice_min_labels": int(inc_cfg.get("choice_min_distinct_labels", 2)),
        "choice_res": [re.compile(str(p)) for p in (inc_cfg.get("choice_label_patterns") or ())],
        "bare_choice_res": [re.compile(str(p)) for p in (inc_cfg.get("bare_sequential_choice_patterns") or ())],
        "prompt_res": [
            re.compile(_tr_lower(str(p)))
            for group in ("question_word_patterns", "imperative_patterns", "blank_patterns")
            for p in (inc_cfg.get(group) or ())
        ],
    }


def has_choice_options(raw_question: str, rules: dict[str, Any] | None) -> bool:
    """Return True iff `raw_question` contains >=2 distinct choice labels or bare sequential A/B options."""
    if not rules:
        return False
    text = str(raw_question or "")
    if not text:
        return False
    labels: set[str] = set()
    for pat in rules["choice_res"]:
        for m in pat.finditer(text):
            labels.add(m.group(1).upper())
            if len(labels) >= rules["choice_min_labels"]:
                return True
    for pat in rules.get("bare_choice_res", ()):
        if pat.search(text):
            return True
    return False


def is_incomplete_question(raw_question: str, rules: dict[str, Any] | None) -> bool:
    """Return True iff a non-choice question is truncated or lacks any question/imperative/blank cue."""
    if not rules:
        return False
    text = str(raw_question or "").strip()
    if not text:
        return True

    # Exempt choice questions using the shared has_choice_options helper
    if has_choice_options(text, rules):
        return False

    # (a) Ends with ':' or ','
    if text.endswith(rules["trailing_chars"]):
        return True

    # (c) Shorter than min_chars without '?', '$', or '\'
    if len(text) < rules["min_chars"] and not any(ch in text for ch in rules["short_exempt_chars"]):
        return True

    # (b) Contains no question cue, imperative verb, or blank placeholder
    low = _tr_lower(text)
    if not any(pat.search(low) for pat in rules["prompt_res"]):
        return True

    return False


def filter_eligible_traces(
    records: list[dict[str, Any]],
    elig_cfg: dict[str, Any],
    *,
    max_total_tokens: int = 4096,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply universal Faz 5 eligibility rules and return `(eligible_records, stats)`."""
    manual_exclude = {str(k) for k in (elig_cfg.get("manual_exclude_ids") or {}).keys()}
    exclude_easy = bool(elig_cfg.get("exclude_easy_true", True))
    req_cons = str(elig_cfg.get("required_consistency", "consistent"))
    require_boxed = bool(elig_cfg.get("require_boxed_after_think", True))
    allowed_domains = {str(d) for d in (elig_cfg.get("allowed_domains") or ("math", "science"))}
    patterns = [
        re.compile(_tr_lower(str(p))) for p in (elig_cfg.get("figure_patterns") or ())
    ]
    inc_rules = _compile_incomplete_rules(elig_cfg.get("incomplete_question"))

    dropped: Counter[str] = Counter(
        {
            "manual_exclude": 0,
            "easy_true": 0,
            "consistency": 0,
            "no_boxed": 0,
            "question_has_boxed": 0,
            "domain": 0,
            "figure": 0,
            "missing_choices": 0,
            "incomplete_question": 0,
            "over_max_tokens": 0,
        }
    )
    kept: list[dict[str, Any]] = []
    for rec in records:
        if str(rec.get("question_id") or "") in manual_exclude:
            dropped["manual_exclude"] += 1
            continue
        if exclude_easy and rec.get("easy") is True:
            dropped["easy_true"] += 1
            continue
        if req_cons and rec.get("consistency") != req_cons:
            dropped["consistency"] += 1
            continue
        if require_boxed:
            asst = str((rec.get("messages") or [{}, {}])[1].get("content") or "")
            if "\\boxed{" not in _after_think(asst):
                dropped["no_boxed"] += 1
                continue
        raw_user_text = str((rec.get("messages") or [{}])[0].get("content") or "")
        if "boxed" in raw_user_text.lower() and "\\boxed" in raw_user_text:
            dropped["question_has_boxed"] += 1
            continue
        if str(rec.get("domain") or "") not in allowed_domains:
            dropped["domain"] += 1
            continue
        user_text = _tr_lower(raw_user_text)
        if any(pat.search(user_text) for pat in patterns):
            dropped["figure"] += 1
            continue
        if str(rec.get("answer_type") or "").strip().lower() == "choice" and not has_choice_options(
            raw_user_text, inc_rules
        ):
            dropped["missing_choices"] += 1
            continue
        if is_incomplete_question(raw_user_text, inc_rules):
            dropped["incomplete_question"] += 1
            continue
        if int(rec.get("total_tokens") or 0) > max_total_tokens:
            dropped["over_max_tokens"] += 1
            continue
        kept.append(rec)

    return kept, {
        "input": len(records),
        "eligible": len(kept),
        "dropped": dict(dropped),
    }


def _largest_remainder_alloc(total: int, weights: dict[Any, float]) -> dict[Any, int]:
    weight_sum = sum(weights.values())
    if total <= 0 or weight_sum <= 0:
        return {k: 0 for k in weights}
    alloc: dict[Any, int] = {}
    remainders: list[tuple[float, Any]] = []
    used = 0
    for k in sorted(weights.keys(), key=lambda x: str(x)):
        exact = total * (weights[k] / weight_sum)
        base = int(math.floor(exact))
        alloc[k] = base
        used += base
        remainders.append((exact - base, str(k), k))
    for _, _, k in sorted(remainders, key=lambda item: (-item[0], item[1])):
        if used >= total:
            break
        alloc[k] += 1
        used += 1
    return alloc


def _compute_mid_cell_quotas(
    size: int,
    bucket_ratios: dict[str, float],
    domain_ratios: dict[str, float],
    choice_fraction: float,
) -> dict[tuple[str, str, bool], int]:
    """Compute exact integer cell quotas for `(domain, bucket, is_choice)` matching all three margins."""
    dom_totals = _largest_remainder_alloc(size, domain_ratios)
    bkt_totals = _largest_remainder_alloc(size, bucket_ratios)
    total_choice = int(round(size * choice_fraction))

    # Build (domain, bucket) table preserving both domain and bucket totals cleanly
    db_quotas: dict[tuple[str, str], int] = {}
    dom_keys = sorted(dom_totals.keys())
    bkt_keys = sorted(bkt_totals.keys())
    rem_bkt = dict(bkt_totals)
    for d in dom_keys[:-1]:
        d_alloc = _largest_remainder_alloc(dom_totals[d], {b: bucket_ratios[b] for b in bkt_keys})
        for b in bkt_keys:
            val = min(d_alloc[b], rem_bkt[b])
            db_quotas[(d, b)] = val
            rem_bkt[b] -= val
        deficit = dom_totals[d] - sum(db_quotas[(d, b)] for b in bkt_keys)
        for b in sorted(bkt_keys, key=lambda x: (-rem_bkt[x], x)):
            if deficit <= 0:
                break
            take = min(deficit, rem_bkt[b])
            db_quotas[(d, b)] += take
            rem_bkt[b] -= take
            deficit -= take
    last_d = dom_keys[-1]
    for b in bkt_keys:
        db_quotas[(last_d, b)] = rem_bkt[b]

    # Allocate exact choice counts per domain summing to total_choice, then across buckets inside each domain
    dom_choice = _largest_remainder_alloc(total_choice, {d: float(dom_totals[d]) for d in dom_keys})
    cells: dict[tuple[str, str, bool], int] = {}
    for d in dom_keys:
        b_ch = _largest_remainder_alloc(dom_choice[d], {b: float(db_quotas[(d, b)]) for b in bkt_keys})
        for b in bkt_keys:
            tot_db = db_quotas[(d, b)]
            c_cnt = min(b_ch[b], tot_db)
            cells[(d, b, True)] = c_cnt
            cells[(d, b, False)] = tot_db - c_cnt
    return cells


def _compute_single_bucket_quotas(
    size: int,
    bucket: str,
    domain_ratios: dict[str, float],
    choice_fraction: float,
) -> dict[tuple[str, str, bool], int]:
    dom_totals = _largest_remainder_alloc(size, domain_ratios)
    total_choice = int(round(size * choice_fraction))
    dom_choice = _largest_remainder_alloc(total_choice, {d: float(dom_totals[d]) for d in sorted(dom_totals)})
    cells: dict[tuple[str, str, bool], int] = {}
    for d in sorted(dom_totals):
        c_cnt = min(dom_choice[d], dom_totals[d])
        cells[(d, bucket, True)] = c_cnt
        cells[(d, bucket, False)] = dom_totals[d] - c_cnt
    return cells


def _compute_trans_quotas(
    size: int,
    bucket_ratios: dict[str, float],
    choice_fraction: float,
    *,
    domain: str = "math",
) -> dict[tuple[str, str, bool], int]:
    bkt_totals = _largest_remainder_alloc(size, bucket_ratios)
    total_choice = int(round(size * choice_fraction))
    bkt_choice = _largest_remainder_alloc(total_choice, {b: float(bkt_totals[b]) for b in sorted(bkt_totals)})
    cells: dict[tuple[str, str, bool], int] = {}
    for b in sorted(bkt_totals):
        c_cnt = min(bkt_choice[b], bkt_totals[b])
        cells[(domain, b, True)] = c_cnt
        cells[(domain, b, False)] = bkt_totals[b] - c_cnt
    return cells


def _pick_one_trace_per_question(
    records: list[dict[str, Any]],
    *,
    rng: random.Random,
    exclude_qids: set[str] | None = None,
) -> list[dict[str, Any]]:
    by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        qid = str(rec["question_id"])
        if exclude_qids and qid in exclude_qids:
            continue
        by_q[qid].append(rec)
    picked: list[dict[str, Any]] = []
    for qid in sorted(by_q.keys()):
        cands = sorted(by_q[qid], key=lambda r: str(r["id"]))
        picked.append(cands[0] if len(cands) == 1 else rng.choice(cands))
    return picked


def _difficulty_bin_key(rec: dict[str, Any]) -> str:
    diff = rec.get("difficulty")
    if diff is None:
        return "unknown"
    try:
        return f"{round(float(diff), 1):.1f}"
    except (TypeError, ValueError):
        return "unknown"


def _sample_proportional_by_difficulty(
    pool: list[dict[str, Any]],
    k: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if k <= 0:
        return []
    if k >= len(pool):
        return list(pool)
    bins: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(pool, key=lambda x: str(x["id"])):
        bins[_difficulty_bin_key(r)].append(r)
    alloc = _largest_remainder_alloc(k, {b: float(len(v)) for b, v in bins.items()})
    # Clamp allocations to available counts and redistribute any overflow deterministically
    overflow = 0
    for b in sorted(alloc.keys()):
        if alloc[b] > len(bins[b]):
            overflow += alloc[b] - len(bins[b])
            alloc[b] = len(bins[b])
    if overflow > 0:
        for b in sorted(bins.keys(), key=lambda x: (-(len(bins[x]) - alloc[x]), x)):
            if overflow <= 0:
                break
            cap = len(bins[b]) - alloc[b]
            if cap > 0:
                add = min(cap, overflow)
                alloc[b] += add
                overflow -= add
    chosen: list[dict[str, Any]] = []
    for b in sorted(bins.keys()):
        take = alloc[b]
        if take > 0:
            chosen.extend(rng.sample(bins[b], k=take))
    return chosen


def _sample_by_cell_quotas(
    records: list[dict[str, Any]],
    cell_quotas: dict[tuple[str, str, bool], int],
    *,
    rng: random.Random,
    subset_name: str,
    exclude_qids: set[str] | None = None,
    allow_shortfall: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # Group traces by question_id and cell; ensure each question appears at most once!
    by_cell_q: dict[tuple[str, str, bool], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        qid = str(rec["question_id"])
        if exclude_qids and qid in exclude_qids:
            continue
        cell = (str(rec["domain"]), str(rec["length_bucket"]), str(rec.get("answer_type")) == "choice")
        if cell in cell_quotas:
            by_cell_q[cell][qid].append(rec)

    used_qids: set[str] = set()
    chosen: list[dict[str, Any]] = []
    shortfalls: list[dict[str, Any]] = []

    # Process rarer cells first so shared questions don't starve tight strata
    ordered_cells = sorted(
        cell_quotas.keys(),
        key=lambda c: (len(by_cell_q.get(c, {})), c[0], c[1], int(not c[2])),
    )
    for cell in ordered_cells:
        need = int(cell_quotas[cell])
        if need <= 0:
            continue
        q_map = by_cell_q.get(cell, {})
        avail_pool: list[dict[str, Any]] = []
        for qid in sorted(q_map.keys()):
            if qid in used_qids:
                continue
            cands = sorted(q_map[qid], key=lambda r: str(r["id"]))
            avail_pool.append(cands[0] if len(cands) == 1 else rng.choice(cands))
        if len(avail_pool) < need:
            if not allow_shortfall:
                dom, bkt, is_ch = cell
                ch_lbl = "choice" if is_ch else "non_choice"
                raise ValueError(
                    f"[{subset_name}] Insufficient stratum ({dom}, {bkt}, {ch_lbl}): "
                    f"need {need}, available {len(avail_pool)}."
                )
            shortfalls.append(
                {
                    "domain": cell[0],
                    "bucket": cell[1],
                    "is_choice": cell[2],
                    "need": need,
                    "got": len(avail_pool),
                }
            )
            picked = avail_pool
        else:
            picked = _sample_proportional_by_difficulty(avail_pool, need, rng)
        for rec in picked:
            used_qids.add(str(rec["question_id"]))
            chosen.append(rec)

    chosen.sort(key=lambda r: str(r["id"]))
    return chosen, {"shortfalls": shortfalls}


def _answer_type_group(answer_type: str | None, group_map: dict[str, list[str]]) -> str:
    at = str(answer_type or "").strip().lower()
    for group_name, members in group_map.items():
        if at in {str(m).lower() for m in members}:
            return str(group_name)
    return "expr"


def match_trans_to_all(
    trans_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    match_cfg: dict[str, Any],
    *,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One-to-one match every `S1K-trans` trace to a unique `sft_all` math question by group & token length."""
    allowed_domain = str(match_cfg.get("allowed_domain", "math"))
    init_tol = int(match_cfg.get("initial_token_tolerance", 100))
    step_tol = int(match_cfg.get("tolerance_step", 50))
    max_tol = int(match_cfg.get("max_token_tolerance", 300))
    group_map = dict(
        match_cfg.get("answer_type_groups")
        or {"choice": ["choice"], "numeric": ["int", "float", "frac"], "expr": ["expr"]}
    )

    tolerances = list(range(init_tol, max_tol + 1, step_tol))
    if tolerances[-1] < max_tol:
        tolerances.append(max_tol)

    # Index candidates by group, sorted by (total_tokens, id) for fast bisect lookup & determinism
    cands_by_group: dict[str, list[tuple[int, str, dict[str, Any]]]] = defaultdict(list)
    for rec in candidate_records:
        if str(rec.get("domain")) != allowed_domain:
            continue
        grp = _answer_type_group(rec.get("answer_type"), group_map)
        cands_by_group[grp].append((int(rec["total_tokens"]), str(rec["id"]), rec))
    for grp in cands_by_group:
        cands_by_group[grp].sort(key=lambda x: (x[0], x[1]))

    token_keys: dict[str, list[int]] = {
        grp: [item[0] for item in items] for grp, items in cands_by_group.items()
    }

    # Order trans records by rarest group first, then deterministic id
    trans_ordered = sorted(
        trans_records,
        key=lambda r: (
            len(cands_by_group.get(_answer_type_group(r.get("answer_type"), group_map), [])),
            str(r["id"]),
        ),
    )

    used_qids: set[str] = set()
    used_ids: set[str] = set()
    matched_records: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []

    for tr in trans_ordered:
        grp = _answer_type_group(tr.get("answer_type"), group_map)
        t_tok = int(tr["total_tokens"])
        items = cands_by_group.get(grp, [])
        t_keys = token_keys.get(grp, [])
        found: tuple[int, str, dict[str, Any], int] | None = None

        for tol in tolerances:
            lo = bisect.bisect_left(t_keys, t_tok - tol)
            hi = bisect.bisect_right(t_keys, t_tok + tol)
            best_diff: int | None = None
            best_item: tuple[int, str, dict[str, Any]] | None = None
            for idx in range(lo, hi):
                cand_tok, cand_id, cand_rec = items[idx]
                cq = str(cand_rec["question_id"])
                if cq in used_qids or cand_id in used_ids:
                    continue
                diff = abs(cand_tok - t_tok)
                if best_diff is None or diff < best_diff or (diff == best_diff and cand_id < best_item[1]):  # type: ignore[index]
                    best_diff = diff
                    best_item = (cand_tok, cand_id, cand_rec)
            if best_item is not None and best_diff is not None:
                found = (best_item[0], best_item[1], best_item[2], tol)
                break

        if found is None:
            raise ValueError(
                f"[S1K-match] Unable to match trans trace {tr['id']} (group={grp}, total_tokens={t_tok}) "
                f"within max tolerance {max_tol}."
            )
        m_tok, m_id, m_rec, tol_used = found
        used_qids.add(str(m_rec["question_id"]))
        used_ids.add(m_id)
        matched_records.append(m_rec)
        pairs.append(
            {
                "trans_id": str(tr["id"]),
                "match_id": m_id,
                "answer_type_group": grp,
                "trans_tokens": t_tok,
                "match_tokens": m_tok,
                "token_diff": abs(m_tok - t_tok),
                "tolerance_used": tol_used,
            }
        )

    matched_records.sort(key=lambda r: str(r["id"]))
    pairs.sort(key=lambda p: p["trans_id"])
    return matched_records, pairs


def build_all_subsets(
    sft_all: list[dict[str, Any]],
    sft_trans: list[dict[str, Any]],
    sft_val: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Build all 7 free-path Faz 5 subsets deterministically with strict nesting & disjointness."""
    seed = int(cfg.get("seed", 0))
    max_tok = int(cfg.get("max_total_tokens", 4096))
    tok_dir = str(cfg.get("tokenizer_dir", "models/bilge-9b-tokenizer-plain"))
    b_cfg = dict(cfg.get("buckets") or {"short_max": 1000, "medium_max": 2500, "long_max": 4096})
    inst_pats = list(cfg.get("instruction_patterns") or ())
    keep_cues = list(cfg.get("instruction_keep_cues") or ())
    elig_cfg = cfg["eligibility"]
    props = cfg["proportions"]
    sizes = cfg["sizes"]
    match_cfg = cfg["match"]

    bkt_mid = dict(props["bucket_mid"])
    dom_ratios = dict(props["domain"])
    ch_frac = float(props["choice_fraction"])

    rng = random.Random(seed)

    # 0. Instruction cleaning BEFORE eligibility across ALL three inputs
    all_clean, all_cstats = clean_question_instructions(
        sft_all, inst_pats, tokenizer=tokenizer, tokenizer_dir=tok_dir, bucket_cfg=b_cfg, keep_cues=keep_cues
    )
    trans_clean, trans_cstats = clean_question_instructions(
        sft_trans, inst_pats, tokenizer=tokenizer, tokenizer_dir=tok_dir, bucket_cfg=b_cfg, keep_cues=keep_cues
    )
    val_clean, val_cstats = clean_question_instructions(
        sft_val, inst_pats, tokenizer=tokenizer, tokenizer_dir=tok_dir, bucket_cfg=b_cfg, keep_cues=keep_cues
    )

    all_elig, all_estats = filter_eligible_traces(all_clean, elig_cfg, max_total_tokens=max_tok)
    trans_elig, trans_estats = filter_eligible_traces(trans_clean, elig_cfg, max_total_tokens=max_tok)
    val_elig, val_estats = filter_eligible_traces(val_clean, elig_cfg, max_total_tokens=max_tok)

    # 1. S2K-mid (2000, medium+long, 57/43, 60/40, 10% choice)
    q_s2k = _compute_mid_cell_quotas(int(sizes["s2k_mid"]), bkt_mid, dom_ratios, ch_frac)
    s2k_mid, _ = _sample_by_cell_quotas(all_elig, q_s2k, rng=rng, subset_name="S2K-mid")

    # 2. S1K-mid (1000, STRICT subset of S2K-mid)
    q_s1k = _compute_mid_cell_quotas(int(sizes["s1k_mid"]), bkt_mid, dom_ratios, ch_frac)
    s1k_mid, _ = _sample_by_cell_quotas(s2k_mid, q_s1k, rng=rng, subset_name="S1K-mid")
    s1k_mid_qids = {str(r["question_id"]) for r in s1k_mid}

    # 3. S1K-mix (500 from S1K-mid + 500 short disjoint from S1K-mid)
    mix_mid_sz = int(sizes["s1k_mix_mid"])
    mix_short_sz = int(sizes["s1k_mix_short"])
    q_mix_mid = _compute_mid_cell_quotas(mix_mid_sz, bkt_mid, dom_ratios, ch_frac)
    mix_mid, _ = _sample_by_cell_quotas(s1k_mid, q_mix_mid, rng=rng, subset_name="S1K-mix:mid")

    q_mix_short = _compute_single_bucket_quotas(mix_short_sz, "short", dom_ratios, ch_frac)
    mix_short, _ = _sample_by_cell_quotas(
        all_elig,
        q_mix_short,
        rng=rng,
        subset_name="S1K-mix:short",
        exclude_qids=s1k_mid_qids,
    )
    s1k_mix = sorted(mix_mid + mix_short, key=lambda r: str(r["id"]))

    # 4. S1K-trans (1000 from sft_trans, math, 57/43, 10% choice)
    q_trans = _compute_trans_quotas(int(sizes["s1k_trans"]), bkt_mid, ch_frac, domain="math")
    s1k_trans, _ = _sample_by_cell_quotas(trans_elig, q_trans, rng=rng, subset_name="S1K-trans")

    # 5. S1K-match (1000 from sft_all math, 1-1 matched to S1K-trans)
    s1k_match, match_pairs = match_trans_to_all(s1k_trans, all_elig, match_cfg, seed=seed)

    # 6. val-200 (from sft_val, same ratios as S1K-mid, allow shortfall & report)
    q_val = _compute_mid_cell_quotas(int(sizes["val_200"]), bkt_mid, dom_ratios, ch_frac)
    val_200, val_meta = _sample_by_cell_quotas(
        val_elig,
        q_val,
        rng=rng,
        subset_name="val-200",
        allow_shortfall=True,
    )

    # 7. smoke-64 (from S1K-mix short half, total_tokens < 1000)
    short_for_smoke = [r for r in mix_short if int(r["total_tokens"]) < 1000]
    smoke_n = int(sizes["smoke_64"])
    if len(short_for_smoke) < smoke_n:
        raise ValueError(f"[smoke-64] Need {smoke_n} short (<1000) records from S1K-mix, got {len(short_for_smoke)}.")
    smoke_64 = sorted(
        _sample_proportional_by_difficulty(short_for_smoke, smoke_n, rng),
        key=lambda r: str(r["id"]),
    )

    # Sanity guard: val-200 MUST have 0 question overlap with every training subset
    subsets = {
        "S2K-mid": s2k_mid,
        "S1K-mid": s1k_mid,
        "S1K-mix": s1k_mix,
        "S1K-trans": s1k_trans,
        "S1K-match": s1k_match,
        "val-200": val_200,
        "smoke-64": smoke_64,
    }
    val_qids = {str(r["question_id"]) for r in val_200}
    for name, rows in subsets.items():
        if name == "val-200":
            continue
        ov = val_qids & {str(r["question_id"]) for r in rows}
        if ov:
            raise ValueError(f"val-200 overlaps with {name} on {len(ov)} question IDs (e.g. {sorted(ov)[:3]}).")

    return {
        "subsets": subsets,
        "cleaning_stats": {
            "sft_all": {
                "input": all_cstats["input"],
                "cleaned_count": all_cstats["cleaned_count"],
                "top_removed": all_cstats["removed_sentences"].most_common(20),
            },
            "sft_trans": {
                "input": trans_cstats["input"],
                "cleaned_count": trans_cstats["cleaned_count"],
                "top_removed": trans_cstats["removed_sentences"].most_common(20),
            },
            "sft_val": {
                "input": val_cstats["input"],
                "cleaned_count": val_cstats["cleaned_count"],
                "top_removed": val_cstats["removed_sentences"].most_common(20),
            },
        },
        "eligibility_stats": {
            "sft_all": all_estats,
            "sft_trans": trans_estats,
            "sft_val": val_estats,
        },
        "match_pairs": match_pairs,
        "val_shortfall": val_meta["shortfalls"],
    }


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _fmt_counter(counter: Counter[str]) -> str:
    return ", ".join(f"`{k}`: {v:,}" for k, v in sorted(counter.items(), key=lambda x: (-x[1], x[0])))


def render_subsets_report_md(
    *,
    subsets: dict[str, list[dict[str, Any]]],
    eligibility_stats: dict[str, dict[str, Any]],
    match_pairs: list[dict[str, Any]],
    val_shortfall: list[dict[str, Any]],
    git_hash: str,
    seed: int,
    version: str,
    cleaning_stats: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Render `reports/subsets.md` with distributions, quantiles, overlap matrix, and match diffs (no eval text)."""
    lines: list[str] = [
        f"# Faz 5: Alt Kümeler Raporu (`reports/subsets.md` — `{version}`)",
        "",
        f"- **Git hash:** `{git_hash}` · **Seed:** `{seed}` · **Sürüm:** `{version}` · **Yol:** ücretsiz (`≤ 4096` token)",
        "",
        "## 1. Yönerge Temizliği ve Uygunluk Filtresi Özeti",
        "",
        "| Girdi | Giren İz | `question_cleaned` | Uygun İz | `manual_exclude` | `easy_true` | `consistency` | `no_boxed` | `question_has_boxed` | `domain` | `figure` | `missing_choices` | `incomplete_question` | `over_max_tokens` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for src_name, st in eligibility_stats.items():
        dr = st["dropped"]
        q_cl = int((cleaning_stats or {}).get(src_name, {}).get("cleaned_count", 0))
        lines.append(
            f"| `{src_name}` | {st['input']:,} | {q_cl:,} | {st['eligible']:,} | "
            f"{dr.get('manual_exclude', 0):,} | {dr.get('easy_true', 0):,} | "
            f"{dr.get('consistency', 0):,} | {dr.get('no_boxed', 0):,} | "
            f"{dr.get('question_has_boxed', 0):,} | {dr.get('domain', 0):,} | "
            f"{dr.get('figure', 0):,} | {dr.get('missing_choices', 0):,} | "
            f"{dr.get('incomplete_question', 0):,} | {dr.get('over_max_tokens', 0):,} |"
        )
    lines.append("")

    if val_shortfall:
        lines.extend(
            [
                "> [!NOTE]",
                "> **`val-200` eksik tabakalar** (başka tabakadan doldurulmadı):",
            ]
        )
        for sf in val_shortfall:
            ch_lbl = "choice" if sf["is_choice"] else "non_choice"
            lines.append(f"> - `({sf['domain']}, {sf['bucket']}, {ch_lbl})`: hedef {sf['need']}, bulunan {sf['got']}")
        lines.append("")

    lines.extend(
        [
            "## 2. Küme Özeti ve Token Dağılımları",
            "",
            "> **Not:** `S1K-mix` ile `S1K-mid` aynı örnek sayısındadır (`1.000`), ancak kısa/orta-uzun karışımı nedeniyle **toplam token sayıları farklıdır**.",
            "",
            "| Küme | Kayıt | Toplam Token | `question_cleaned` | Soruda `\\boxed` | `think_tokens` (p10 / med / p90) | `total_tokens` (p10 / med / p90) |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for name, rows in subsets.items():
        th = sorted(int(r["think_tokens"]) for r in rows)
        tt = sorted(int(r["total_tokens"]) for r in rows)
        tot_tok = sum(tt)
        q_cl = sum(1 for r in rows if r.get("question_cleaned") is True)
        q_bx = sum(1 for r in rows if "\\boxed" in str((r.get("messages") or [{}])[0].get("content") or ""))
        lines.append(
            f"| `{name}` | {len(rows):,} | {tot_tok:,} | {q_cl:,} | {q_bx:,} | "
            f"{_percentile(th, 0.1):.0f} / {_percentile(th, 0.5):.0f} / {_percentile(th, 0.9):.0f} | "
            f"{_percentile(tt, 0.1):.0f} / {_percentile(tt, 0.5):.0f} / {_percentile(tt, 0.9):.0f} |"
        )
    lines.append("")

    lines.append("## 3. Küme Bazında Dağılımlar")
    lines.append("")
    for name, rows in subsets.items():
        dom_c = Counter(str(r["domain"]) for r in rows)
        bkt_c = Counter(str(r["length_bucket"]) for r in rows)
        at_c = Counter(str(r["answer_type"]) for r in rows)
        diff_c = Counter(_difficulty_bin_key(r) for r in rows)
        src_c = Counter(str(r["source"]) for r in rows)
        lines.extend(
            [
                f"### `{name}` ({len(rows):,} kayıt)",
                f"- **Alan:** {_fmt_counter(dom_c)}",
                f"- **Kova:** {_fmt_counter(bkt_c)}",
                f"- **`answer_type`:** {_fmt_counter(at_c)}",
                f"- **Zorluk:** {_fmt_counter(diff_c)}",
                f"- **Kaynak:** {_fmt_counter(src_c)}",
                "",
            ]
        )

    # Overlap Matrix (question_id)
    names = list(subsets.keys())
    qid_sets = {n: {str(r["question_id"]) for r in subsets[n]} for n in names}
    lines.extend(
        [
            "## 4. Kümeler Arası Soru (`question_id`) Örtüşme Matrisi",
            "",
            "| Küme | " + " | ".join(f"`{n}`" for n in names) + " |",
            "|---|" + "|".join("---:" for _ in names) + "|",
        ]
    )
    for n1 in names:
        vals = [f"{len(qid_sets[n1] & qid_sets[n2]):,}" for n2 in names]
        lines.append(f"| `{n1}` | " + " | ".join(vals) + " |")
    lines.append("")

    # S1K-trans <-> S1K-match diff summary
    diffs = [int(p["token_diff"]) for p in match_pairs]
    tols = Counter(str(p["tolerance_used"]) for p in match_pairs)
    mean_diff = (sum(diffs) / len(diffs)) if diffs else 0.0
    max_diff = max(diffs) if diffs else 0
    lines.extend(
        [
            "## 5. `S1K-trans` ↔ `S1K-match` Eşleme Farkı",
            "",
            f"- **Çift sayısı:** `{len(match_pairs):,}`",
            f"- **Ortalama `|total_tokens farkı|`:** `{mean_diff:.2f}`",
            f"- **En büyük `|total_tokens farkı|`:** `{max_diff}`",
            f"- **Kullanılan tolerans dağılımı:** {_fmt_counter(tols)}",
            "",
        ]
    )
    return "\n".join(lines)
