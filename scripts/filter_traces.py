"""CLI to run Faz 4 trace-level filtering on pool_cold, pool_val, and pool_trans (never touches pool_rl)."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bilgecot.data.decontam import collect_eval_corpus
from bilgecot.data.filter_pipeline import (
    load_filters_config,
    render_filter_report_md,
    run_filter_pipeline,
    validate_disjoint_question_ids,
    write_rejected_jsonl,
    write_rejected_samples_md,
    write_sample100_review_md,
)
from bilgecot.data.pool import load_yaml_config


def _git_hash() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        if not sha:
            return "unknown"
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Faz 4 trace filtering CLI (does not touch pool_rl).")
    parser.add_argument("--config", type=Path, default=Path("configs/filters.yaml"))
    parser.add_argument("--pool-config", type=Path, default=None)
    parser.add_argument("--profile", type=str, choices=["free", "full"], default=None)
    parser.add_argument("--workers", type=int, default=None, help="Defaults to config workers.")
    parser.add_argument("--limit", type=int, default=None, help="Optional trace limit per split for dry runs.")
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    cfg = load_filters_config(args.config)
    pool_cfg_path = args.pool_config or Path(cfg.get("pool_config", "configs/pool.yaml"))
    pool_cfg = load_yaml_config(pool_cfg_path)
    webinstruct_rel_tol = float((pool_cfg.get("gold_matching") or {}).get("webinstruct_rel_tol", 0.01))
    profile = args.profile or str(cfg.get("profile", "free"))
    eff_workers = int(args.workers if args.workers is not None else cfg.get("workers", 4))
    seed = int(cfg.get("seed", 0))

    inputs = cfg["inputs"]
    split_questions = {
        "cold": _load_jsonl(Path(inputs["cold"])),
        "val": _load_jsonl(Path(inputs["val"])),
        "trans": _load_jsonl(Path(inputs["trans"])),
    }
    validate_disjoint_question_ids(split_questions)

    eval_records, eval_hashes, yks_present = collect_eval_corpus(
        Path(inputs.get("eval_dir", "data/eval")),
        yks_subdir=str(inputs.get("yks_subdir", "yks")),
    )

    git_hash = _git_hash()
    run_id = args.run_id or f"filter_{profile}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    runs_dir = Path(cfg["outputs"].get("runs_dir", "outputs/filter"))
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    split_kept: dict[str, list[dict[str, Any]]] = {}
    all_rejected: list[dict[str, Any]] = []
    split_summaries: dict[str, dict[str, Any]] = {}

    for split_name in ("cold", "val", "trans"):
        qs = split_questions[split_name]
        if not qs:
            continue
        kept, rejected, sm = run_filter_pipeline(
            qs,
            cfg=cfg,
            profile=profile,
            webinstruct_rel_tol=webinstruct_rel_tol,
            eval_records=eval_records,
            workers=eff_workers,
            limit=args.limit,
            seed=seed,
        )
        split_kept[split_name] = kept
        all_rejected.extend(rejected)
        split_summaries[split_name] = sm
        print(
            f"[{split_name}] traces={sm['traces_in']:,} -> kept={sm['traces_kept']:,} "
            f"({100.0 * sm['keep_rate']:.2f}%) | filters={sm['filter_counts']}"
        )

    lang_ver = str((cfg.get("language") or {}).get("metric_version", "v2_formula_filter"))
    full_report = {
        "run_id": run_id,
        "git_hash": git_hash,
        "seed": seed,
        "profile": profile,
        "limit": args.limit,
        "workers": eff_workers,
        "webinstruct_rel_tol": webinstruct_rel_tol,
        "lang_metric_version": lang_ver,
        "yks_present": yks_present,
        "eval_file_hashes_sha256": eval_hashes,
        "splits": split_summaries,
    }
    report_md = render_filter_report_md(
        split_summaries=split_summaries,
        profile=profile,
        git_hash=git_hash,
        seed=seed,
        lang_metric_version=lang_ver,
        webinstruct_rel_tol=webinstruct_rel_tol,
    )

    # Save run artifacts under outputs/filter/<run_id>/
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "git_hash": git_hash,
                "seed": seed,
                "profile": profile,
                "limit": args.limit,
                "workers": eff_workers,
                "webinstruct_rel_tol": webinstruct_rel_tol,
                "filters_config": cfg,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "filter_report.md").write_text(report_md, encoding="utf-8")

    rep_cfg = cfg.get("report") or {}
    write_rejected_jsonl(run_dir / "rejected.jsonl", all_rejected)
    write_rejected_samples_md(
        run_dir / "rejected_samples.md",
        all_rejected,
        per_reason=int(rep_cfg.get("rejected_examples_per_reason", 10)),
        seed=seed,
    )
    write_sample100_review_md(
        run_dir / "sample100_review.md",
        split_kept.get("cold", []),
        n=int(rep_cfg.get("sample_review_size", 100)),
        seed=seed,
    )

    # Write canonical outputs ONLY on full run (no --limit)
    if args.limit is None:
        outs = cfg["outputs"]
        _write_jsonl(Path(outs["sft_all"]), split_kept.get("cold", []))
        _write_jsonl(Path(outs["sft_val"]), split_kept.get("val", []))
        _write_jsonl(Path(outs["sft_trans"]), split_kept.get("trans", []))
        Path(outs["report_json"]).parent.mkdir(parents=True, exist_ok=True)
        Path(outs["report_json"]).write_text(
            json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        Path(outs["report_md"]).write_text(report_md, encoding="utf-8")
        print(f"Wrote SFT outputs and {outs['report_json']} / {outs['report_md']}")
    else:
        print(f"Dry run (--limit {args.limit}): artifacts saved under {run_dir} (canonical outputs untouched).")


if __name__ == "__main__":
    main()
