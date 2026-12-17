"""Offline rescoring for saved evaluation runs (no model loading required)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from bilgecot.answers import answers_equal, extract_answer
from bilgecot.eval.datasets import read_jsonl, write_jsonl
from bilgecot.eval.metrics import compute_eval_metrics


def find_eval_config_by_run_id(
    run_id: str,
    config_dir: str | Path = "configs/eval",
) -> dict[str, Any] | None:
    """Search `configs/eval/*.yaml` for a config whose `run_id` matches `run_id`."""
    cdir = Path(config_dir)
    if not cdir.is_dir():
        return None
    for path in sorted(cdir.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and str(data.get("run_id", "")) == run_id:
            return data
    return None


def _get_git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or "no-commit"
        )
    except Exception:
        return "no-commit"


def rescore_run(
    run_dir: str | Path,
    *,
    dataset_path_override: str | Path | None = None,
    config_dir: str | Path = "configs/eval",
    compute_tr_ratio: bool = True,
) -> dict[str, Any]:
    """Re-extract and re-grade every sample in `generations.jsonl` without loading any model.

    Works even if `meta.json` and `summary.json` are missing by discovering the matching
    YAML config from `configs/eval/` via `run_id == run_dir.name`.
    Enriches records with dataset metadata (level, subject, category, steps) when available
    and updates/creates `summary.json` with `rescored_at`.
    """
    rdir = Path(run_dir)
    gen_path = rdir / "generations.jsonl"
    meta_path = rdir / "meta.json"
    summary_path = rdir / "summary.json"

    if not gen_path.is_file():
        raise FileNotFoundError(f"Missing generations.jsonl in {rdir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    old_summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {}
    )
    cfg = meta.get("config") or find_eval_config_by_run_id(rdir.name, config_dir=config_dir) or {}

    ds_lookup: dict[str, dict[str, Any]] = {}
    ds_candidate = dataset_path_override or cfg.get("dataset_path")
    if ds_candidate and Path(ds_candidate).is_file():
        for row in read_jsonl(ds_candidate):
            ds_lookup[str(row["id"])] = row

    cfg_answer_type = cfg.get("answer_type")
    prompt_mode = str(cfg.get("prompt_mode") or old_summary.get("prompt_mode") or "base_fewshot")
    enable_thinking = bool(cfg.get("enable_thinking", prompt_mode == "chat_think"))
    k_values = tuple(int(k) for k in cfg.get("k_values", [1]))

    records = read_jsonl(gen_path, skip_truncated_last_line=True)
    updated_records: list[dict[str, Any]] = []
    for rec in records:
        qid = str(rec["id"])
        ds_row = ds_lookup.get(qid, {})
        answer_type = cfg_answer_type or rec.get("answer_type") or ds_row.get("answer_type")
        gold = str(rec.get("gold") if rec.get("gold") is not None else ds_row.get("gold", ""))

        new_samples: list[dict[str, Any]] = []
        for s in rec.get("samples") or []:
            text = str(s.get("text") or "")
            pred = extract_answer(text, answer_type=answer_type)
            is_ok = answers_equal(pred, gold, answer_type=answer_type)
            s_copy = dict(s)
            s_copy["pred"] = pred
            s_copy["correct"] = is_ok
            new_samples.append(s_copy)

        rec_copy = dict(rec)
        rec_copy["answer_type"] = answer_type
        rec_copy["gold"] = gold
        for field in ("category", "steps", "level", "subject"):
            if rec_copy.get(field) is None and ds_row.get(field) is not None:
                rec_copy[field] = ds_row[field]
        rec_copy["samples"] = new_samples
        updated_records.append(rec_copy)

    write_jsonl(gen_path, updated_records)

    metrics = compute_eval_metrics(
        updated_records,
        k_values=k_values,
        tokenizer=None,
        compute_tr_ratio=compute_tr_ratio,
        expect_think_close=(prompt_mode == "chat_think" and enable_thinking),
    )
    if not compute_tr_ratio and (old_summary.get("metrics") or {}).get("mean_tr_ratio") is not None:
        metrics["mean_tr_ratio"] = old_summary["metrics"]["mean_tr_ratio"]

    prev_acc = (old_summary.get("metrics") or {}).get("acc")
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    new_summary = dict(old_summary)
    new_summary.setdefault("run_id", rdir.name)
    new_summary.setdefault("model_name", cfg.get("model_name", cfg.get("model_path")))
    new_summary.setdefault("backend", cfg.get("backend"))
    new_summary.setdefault("dataset_name", cfg.get("dataset_name"))
    new_summary.setdefault("prompt_mode", prompt_mode)
    new_summary.setdefault("repetition_penalty", float(cfg.get("repetition_penalty", 1.0)))
    new_summary.setdefault("temperature", float(cfg.get("temperature", 0.0)))
    new_summary.setdefault("max_new_tokens", int(cfg.get("max_new_tokens", 512)))
    new_summary.setdefault("seed", int(cfg.get("seed", 0)))
    new_summary.setdefault("git_hash", meta.get("git_hash", _get_git_hash()))
    if prev_acc is not None:
        new_summary["previous_acc"] = prev_acc
    new_summary["rescored_at"] = now_utc
    new_summary["rescore_git_hash"] = _get_git_hash()
    new_summary["metrics"] = metrics

    summary_path.write_text(
        json.dumps(new_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return new_summary


def compute_matched_subset_comparison(
    left_generations: str | Path,
    right_generations: str | Path,
) -> dict[str, Any]:
    """Compare two runs on their intersecting question IDs (e.g. Mac sub200 vs Kaggle full)."""
    left_rows = {str(r["id"]): r for r in read_jsonl(left_generations, skip_truncated_last_line=True)}
    right_rows = {str(r["id"]): r for r in read_jsonl(right_generations, skip_truncated_last_line=True)}
    shared_ids = sorted(set(left_rows) & set(right_rows))

    left_ok = 0
    right_ok = 0
    same_pred = 0
    for qid in shared_ids:
        l_row = left_rows[qid]
        r_row = right_rows[qid]
        ls = (l_row.get("samples") or [{}])[0]
        rs = (r_row.get("samples") or [{}])[0]
        if ls.get("correct"):
            left_ok += 1
        if rs.get("correct"):
            right_ok += 1
        lp, rp = ls.get("pred"), rs.get("pred")
        atype = l_row.get("answer_type") or r_row.get("answer_type")
        if (lp is None and rp is None) or answers_equal(lp, rp, answer_type=atype):
            same_pred += 1

    return {
        "matched_count": len(shared_ids),
        "left_correct": left_ok,
        "right_correct": right_ok,
        "same_pred": same_pred,
    }
