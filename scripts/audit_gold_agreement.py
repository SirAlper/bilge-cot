"""Audit verified traces directly against RAW reference parquets (DAPO-Math-17k & WebInstruct-verified).

Reports per-source exact matches, tolerant matches, and conflicts, and writes 20 deterministic
sample conflicts to `outputs/pool/<run_id>/ref_conflicts_sample.md`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from bilgecot.data.pool import (
    audit_raw_reference_agreement,
    build_reference_number_index,
    clean_question_text,
    load_barandinho_file,
    load_dapo_math_reference,
    load_webinstruct_reference,
    load_yaml_config,
)


def write_ref_conflicts_sample(
    path: Path,
    conflicts: list[dict[str, Any]],
    *,
    n: int = 20,
    seed: int = 0,
) -> None:
    rng = random.Random(seed)
    ordered = sorted(conflicts, key=lambda r: (str(r.get("source")), str(r.get("id"))))
    chosen = rng.sample(ordered, k=min(n, len(ordered))) if ordered else []
    lines = [
        f"# Ham Referans–İz Çelişki Örneklemi ({len(chosen)} / {len(ordered):,} çelişki, seed={seed})",
        "",
        "Bu dosyadaki örnekler, ham referans cevabı (DAPO / WebInstruct parquet) ile doğrulanmış izlerin",
        "`\\boxed{}` cevaplarının toleranslı karşılaştırıcıyla bile uyuşmadığı vakalardır.",
        "",
    ]
    for i, item in enumerate(chosen, start=1):
        q_preview = str(item.get("question", "")).replace("\n", " ").strip()
        lines.extend(
            [
                f"## {i}. `{item['id']}` (`{item['source']}` vs `{item['ref_name']}`)",
                f"- **Ham `answer_type`:** `{item.get('raw_answer_type')}`",
                f"- **Ham referans cevap:** `{item.get('raw_ref_answer')}`",
                f"- **Doğrulanmış iz `\\boxed{{}}` cevapları:** `{item.get('trace_boxed')}`",
                f"- **Soru:** {q_preview}",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare verified traces against RAW DAPO/WebInstruct reference parquets."
    )
    parser.add_argument("--pool-config", type=Path, default=Path("configs/pool.yaml"))
    parser.add_argument("--run-id", type=str, default="pool_v1", help="Run folder under outputs/pool/.")
    parser.add_argument("--sample-size", type=int, default=20, help="Number of conflicts to sample.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    pool_cfg = load_yaml_config(args.pool_config)
    raw_dir = Path(pool_cfg.get("raw_dir", "data/raw"))
    seed = int(pool_cfg.get("seed", 0))
    gm_cfg = dict(pool_cfg.get("gold_matching") or {})

    # 1. Load RAW reference parquets
    gold_refs: dict[str, dict[str, dict[str, Any]]] = {}
    gold_num_indices: dict[str, dict[float, list[str]]] = {}
    for ref_name, ref_cfg in (pool_cfg.get("gold_references") or {}).items():
        repo_slug = str(ref_cfg["repo_id"]).replace("/", "__")
        paths = [raw_dir / repo_slug / str(f) for f in ref_cfg.get("files", [])]
        if ref_name == "dapo_math_17k":
            gold_refs[ref_name] = load_dapo_math_reference(paths)
            gold_num_indices[ref_name] = build_reference_number_index(gold_refs[ref_name])
        elif ref_name == "webinstruct_verified":
            gold_refs[ref_name] = load_webinstruct_reference(paths)

    # 2. Audit each reference-backed source against its RAW reference parquet
    summaries: list[dict[str, Any]] = []
    all_conflicts: list[dict[str, Any]] = []
    for src_cfg in pool_cfg.get("sources", []):
        ref_name = src_cfg.get("gold_ref")
        if not ref_name or str(ref_name) not in gold_refs:
            continue
        src_name = str(src_cfg["name"])
        repo_slug = str(src_cfg["repo_id"]).replace("/", "__")
        lic = str(src_cfg.get("license") or "")
        def_domain = str(src_cfg.get("default_domain", "math"))

        grouped: list[dict[str, Any]] = []
        for fname in src_cfg.get("files", []):
            fpath = raw_dir / repo_slug / str(fname)
            recs, _ = load_barandinho_file(
                fpath, source_name=src_name, license_name=lic, default_domain=def_domain
            )
            for r in recs:
                r["question"] = clean_question_text(r["question"])
            grouped.extend(recs)

        summary, conflicts = audit_raw_reference_agreement(
            grouped,
            ref_index=gold_refs[str(ref_name)],
            ref_name=str(ref_name),
            source_name=src_name,
            cfg=gm_cfg,
            ref_num_index=gold_num_indices.get(str(ref_name)),
        )
        summaries.append(summary)
        all_conflicts.extend(conflicts)

    print(f"Raw reference audit (webinstruct_rel_tol={gm_cfg.get('webinstruct_rel_tol', 0.01)}):")
    print(f"{'source':30} {'direct_id':>9} {'num_sig':>8} {'not_found':>9} {'exact':>8} {'tolerant':>9} {'conflict':>9} {'rate':>8}")
    for row in summaries:
        print(
            f"{row['source']:30} {row['direct_id_matched']:9,d} {row['num_sig_matched']:8,d} "
            f"{row['ref_not_found']:9,d} {row['exact_match']:8,d} "
            f"{row['tolerant_match']:9,d} {row['conflict']:9,d} {100.0 * row['conflict_rate']:7.2f}%"
        )

    out_dir = Path(pool_cfg.get("outputs_dir", "outputs/pool")) / args.run_id
    sample_path = out_dir / "ref_conflicts_sample.md"
    write_ref_conflicts_sample(sample_path, all_conflicts, n=args.sample_size, seed=seed)
    print(f"Wrote {sample_path} ({min(args.sample_size, len(all_conflicts))} / {len(all_conflicts):,} conflicts)")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
