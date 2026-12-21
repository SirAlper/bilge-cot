"""CLI to build the Faz 3 question pool, run decontamination, create cold/rl/val splits, and write reports."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bilgecot.data.decontam import (
    YKS_PENDING_WARNING,
    check_decontamination,
    collect_eval_corpus,
    load_aligned_embeddings,
    validate_embedding_args,
)
from bilgecot.data.pool import (
    apply_easy_flags,
    audit_raw_reference_agreement,
    build_kaggle_pool_export,
    build_reference_number_index,
    check_download_size_gate,
    clean_question_text,
    clean_question_text_with_stats,
    clean_traces_control_chars,
    compute_easy_rate_stats,
    compute_gold_trace_disagreement,
    deduplicate_questions,
    download_pool_files,
    enforce_license_policy,
    has_answer_leak,
    has_broken_markup,
    is_multi_subquestion,
    is_verifiable_record,
    load_barandinho_file,
    load_dapo_math_reference,
    load_easy_flags,
    load_openthoughts_tr_file,
    load_webinstruct_reference,
    load_yaml_config,
    render_pool_report,
    resolve_gold_for_record,
    resolve_hf_file_specs,
    tag_domain_and_difficulty,
)
from bilgecot.data.splits import assign_splits


def _git_hash() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        if not sha:
            return "unknown"
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_sample50_markdown(path: Path, records: list[dict[str, Any]], *, n: int, seed: int) -> None:
    rng = random.Random(seed)
    pool = sorted(records, key=lambda r: str(r["id"]))
    chosen = rng.sample(pool, k=min(n, len(pool))) if pool else []
    lines = [
        f"# Faz 3 Elle Kontrol Örneklemi ({len(chosen)} soru, seed={seed})",
        "",
        "Her soru için: Türkçe anlaşılırlık + `gold` doğruluğu + tekil soru olma durumunu işaretle.",
        "",
    ]
    for i, rec in enumerate(chosen, start=1):
        q_preview = str(rec.get("question", "")).replace("\n", " ").strip()
        lines.extend(
            [
                f"## {i}. `{rec['id']}` ({rec.get('source')} · `{rec.get('domain')}` · split=`{rec.get('split')}`)",
                f"- **Lisans:** `{rec.get('license')}` · **Gold:** `{rec.get('gold')}` (`{rec.get('gold_source')}`, `{rec.get('answer_type')}`) · **Trace sayısı:** `{len(rec.get('traces') or [])}`",
                f"- **Soru:** {q_preview}",
                "- [ ] Doğru cevap + anlaşılır Türkçe",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Faz 3 question pool, decontam, and splits.")
    parser.add_argument("--pool-config", type=Path, default=Path("configs/pool.yaml"))
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--no-download", action="store_true", help="Use already-downloaded files in raw_dir.")
    parser.add_argument("--dry-run-size", action="store_true", help="Print planned download size and exit.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run_id under outputs/pool/.")
    parser.add_argument("--pool-embeddings", type=Path, default=None, help="Precomputed pool .npy from Kaggle.")
    parser.add_argument("--pool-embedding-ids", type=Path, default=None, help="Matching pool IDs JSON.")
    parser.add_argument("--eval-embeddings", type=Path, default=None, help="Precomputed eval .npy (public/local YKS).")
    parser.add_argument("--eval-embedding-ids", type=Path, default=None, help="Matching eval IDs JSON.")
    parser.add_argument(
        "--easy-flags",
        type=Path,
        default=None,
        help="Optional easy_flags.jsonl from Kaggle to annotate main records with easy & easy_pred.",
    )
    args = parser.parse_args()

    pool_cfg = load_yaml_config(args.pool_config)
    splits_cfg = load_yaml_config(args.splits_config)
    seed = int(pool_cfg.get("seed", 0))
    raw_dir = Path(pool_cfg.get("raw_dir", "data/raw"))
    processed_dir = Path(pool_cfg.get("processed_dir", "data/processed"))
    eval_dir = Path(pool_cfg.get("eval_dir", "data/eval"))
    yks_subdir = str(pool_cfg.get("yks_subdir", "yks"))

    if args.dry_run_size:
        specs = resolve_hf_file_specs(pool_cfg)
        check_download_size_gate(specs, max_bytes=int(pool_cfg.get("max_download_bytes", 5 * 1024**3)))
        return

    if args.no_download:
        file_map: dict[tuple[str, str], Path] = {}
        for src in pool_cfg.get("sources", []):
            repo_slug = str(src["repo_id"]).replace("/", "__")
            for fname in src.get("files", []):
                file_map[(str(src["repo_id"]), str(fname))] = raw_dir / repo_slug / str(fname)
        for ref in (pool_cfg.get("gold_references") or {}).values():
            repo_slug = str(ref["repo_id"]).replace("/", "__")
            for fname in ref.get("files", []):
                file_map[(str(ref["repo_id"]), str(fname))] = raw_dir / repo_slug / str(fname)
    else:
        file_map = download_pool_files(pool_cfg)

    # Validate semantic embedding CLI arguments upfront (all four or none)
    use_semantic_embeddings = validate_embedding_args(
        args.pool_embeddings,
        args.pool_embedding_ids,
        args.eval_embeddings,
        args.eval_embedding_ids,
    )

    # 1. Load gold reference indices
    print("Loading gold reference datasets...")
    gold_refs: dict[str, dict[str, dict[str, Any]]] = {}
    gold_num_indices: dict[str, dict[float, list[str]]] = {}
    for ref_name, ref_cfg in (pool_cfg.get("gold_references") or {}).items():
        paths = [file_map[(str(ref_cfg["repo_id"]), str(f))] for f in ref_cfg.get("files", [])]
        if ref_name == "dapo_math_17k":
            gold_refs[ref_name] = load_dapo_math_reference(paths)
            gold_num_indices[ref_name] = build_reference_number_index(gold_refs[ref_name])
        elif ref_name == "webinstruct_verified":
            gold_refs[ref_name] = load_webinstruct_reference(paths)
        print(f"  {ref_name}: {len(gold_refs[ref_name]):,} reference entries indexed")

    # 2. Load eval corpus (including local data/eval/yks/ if present) & hash every file
    eval_records, eval_file_hashes, yks_present = collect_eval_corpus(eval_dir, yks_subdir=yks_subdir)
    print(f"Loaded {len(eval_records):,} eval questions from {len(eval_file_hashes)} files (yks_present={yks_present})")
    if not yks_present:
        print(f"WARNING: {YKS_PENDING_WARNING}")

    allowed_licenses = list(pool_cfg.get("allowed_licenses") or [])
    base_gm_cfg = dict(pool_cfg.get("gold_matching") or {})
    verif_cfg = dict(pool_cfg.get("verifiability") or {})
    filter_cfg = dict(pool_cfg.get("filters") or {})
    decontam_cfg = dict(pool_cfg.get("decontam") or {})

    main_candidates: list[dict[str, Any]] = []
    trans_candidates: list[dict[str, Any]] = []
    source_stats: dict[str, dict[str, int]] = {}
    trans_stats: dict[str, dict[str, int]] = {}
    raw_ref_audit_rows: list[dict[str, Any]] = []
    raw_ref_conflicts: list[dict[str, Any]] = []

    # 3. Per-source loading, markup cleanup, license gate, gold, verifiability, answer leak, subq
    for src_cfg in pool_cfg.get("sources", []):
        src_name = str(src_cfg["name"])
        repo_id = str(src_cfg["repo_id"])
        lic = str(src_cfg.get("license") or "")
        role = str(src_cfg.get("pool_role", "main"))
        fmt = str(src_cfg.get("format", "barandinho_jsonl_gz"))
        ref_name = src_cfg.get("gold_ref")
        def_domain = str(src_cfg.get("default_domain", "math"))

        src_gm_cfg = dict(base_gm_cfg)
        if "allow_unverified_self_answer" in src_cfg:
            src_gm_cfg["allow_unverified_self_answer"] = bool(src_cfg["allow_unverified_self_answer"])

        grouped: list[dict[str, Any]] = []
        raw_rows = 0
        for fname in src_cfg.get("files", []):
            fpath = file_map[(repo_id, str(fname))]
            if fmt == "barandinho_jsonl_gz":
                recs, n_raw = load_barandinho_file(
                    fpath, source_name=src_name, license_name=lic, default_domain=def_domain
                )
            elif fmt == "openthoughts_jsonl":
                recs, n_raw = load_openthoughts_tr_file(
                    fpath, source_name=src_name, license_name=lic, default_domain=def_domain
                )
            else:
                raise ValueError(f"Unsupported source format: {fmt!r}")
            grouped.extend(recs)
            raw_rows += n_raw

        # Restore \x0c+letters -> \f+letters, strip other control chars, clean markup, drop broken {eq}/{/eq}
        fixed_formfeed_count = 0
        removed_ctrl_count = 0
        trace_fixed_ff_count = 0
        trace_removed_ctrl_count = 0
        broken_markup_count = 0
        if filter_cfg.get("clean_question_markup", True):
            for rec in grouped:
                cleaned_q, q_st = clean_question_text_with_stats(rec["question"])
                rec["question"] = cleaned_q
                fixed_formfeed_count += q_st["fixed_formfeed"]
                removed_ctrl_count += q_st["removed_control_chars"]
                if rec.get("traces"):
                    cleaned_tr, tr_st = clean_traces_control_chars(rec["traces"])
                    rec["traces"] = cleaned_tr
                    trace_fixed_ff_count += tr_st["trace_fixed_formfeed"]
                    trace_removed_ctrl_count += tr_st["trace_removed_control_chars"]
        if filter_cfg.get("reject_broken_markup", True):
            markup_ok: list[dict[str, Any]] = []
            for rec in grouped:
                if has_broken_markup(rec["question"]):
                    broken_markup_count += 1
                else:
                    markup_ok.append(rec)
        else:
            markup_ok = grouped

        # License gate
        lic_ok, _ = enforce_license_policy(markup_ok, allowed_licenses)

        # Gold resolution (reference + number verification + trace conflict check -> drifted-ID -> consensus)
        ref_index = gold_refs.get(str(ref_name)) if ref_name else None
        ref_num_idx = gold_num_indices.get(str(ref_name)) if ref_name else None
        if ref_index is not None and ref_name:
            raw_sum, raw_confs = audit_raw_reference_agreement(
                lic_ok,
                ref_index=ref_index,
                ref_name=str(ref_name),
                source_name=src_name,
                cfg=src_gm_cfg,
                ref_num_index=ref_num_idx,
            )
            raw_ref_audit_rows.append(raw_sum)
            raw_ref_conflicts.extend(raw_confs)

        resolved_gold: list[dict[str, Any]] = []
        id_match_rejected_trace_conflict = 0
        webinstruct_ref_trace_conflict = 0
        for rec in lic_ok:
            r_gold = resolve_gold_for_record(
                rec,
                ref_index,
                ref_name=ref_name,
                cfg=src_gm_cfg,
                ref_num_index=ref_num_idx,
            )
            if r_gold.get("id_match_rejected_trace_conflict"):
                id_match_rejected_trace_conflict += 1
            if r_gold.get("webinstruct_ref_trace_conflict"):
                webinstruct_ref_trace_conflict += 1
            if r_gold.get("gold") is not None:
                if filter_cfg.get("reject_broken_markup", True) and has_broken_markup(r_gold.get("gold")):
                    broken_markup_count += 1
                    continue
                resolved_gold.append(r_gold)

        # Real verifiability filter (rejects String/Other/List, prose gold, unparseable expr)
        verifiable: list[dict[str, Any]] = []
        unverifiable_count = 0
        for r in resolved_gold:
            if is_verifiable_record(r, verif_cfg):
                verifiable.append(r)
            else:
                unverifiable_count += 1

        # Answer-leak filter in question text
        after_leak: list[dict[str, Any]] = []
        answer_leak_count = 0
        if filter_cfg.get("reject_answer_leak", True):
            for r in verifiable:
                if has_answer_leak(r["question"], r.get("gold")):
                    answer_leak_count += 1
                else:
                    after_leak.append(r)
        else:
            after_leak = verifiable

        # Domain/difficulty tag before subquestion check so math/science domain is accurate
        tagged = [tag_domain_and_difficulty(r) for r in after_leak]

        # Multi-subquestion filter
        if filter_cfg.get("reject_multi_subquestion", True):
            after_subq = [r for r in tagged if not is_multi_subquestion(r["question"], domain=r["domain"])]
        else:
            after_subq = tagged

        st = {
            "raw_rows": raw_rows,
            "questions": len(grouped),
            "fixed_formfeed": fixed_formfeed_count,
            "removed_control_chars": removed_ctrl_count,
            "trace_fixed_formfeed": trace_fixed_ff_count,
            "trace_removed_control_chars": trace_removed_ctrl_count,
            "broken_markup": broken_markup_count,
            "after_license": len(lic_ok),
            "id_match_rejected_trace_conflict": id_match_rejected_trace_conflict,
            "webinstruct_ref_trace_conflict": webinstruct_ref_trace_conflict,
            "after_gold": len(resolved_gold),
            "unverifiable_gold": unverifiable_count,
            "after_verifiable": len(verifiable),
            "answer_leak": answer_leak_count,
            "after_subq": len(after_subq),
            "after_dedup": 0,
            "after_decontam": 0,
        }
        if role == "main":
            source_stats[src_name] = st
            main_candidates.extend(after_subq)
        else:
            trans_stats[src_name] = st
            trans_candidates.extend(after_subq)

        print(
            f"[{src_name}] raw={raw_rows:,} -> q={len(grouped):,} (-{broken_markup_count:,} markup) "
            f"-> lic={len(lic_ok):,} (1a_conflict={id_match_rejected_trace_conflict:,}, wi_drop={webinstruct_ref_trace_conflict:,}) "
            f"-> gold={len(resolved_gold):,} -> verif={len(verifiable):,} "
            f"(-{unverifiable_count:,} unv) -> leak_ok={len(after_leak):,} (-{answer_leak_count:,}) -> subq={len(after_subq):,}"
        )

    # 4. Pool-wide question-level deduplication (main pool & translation ablation pool)
    print("Deduplicating main question pool (SHA-256 + MinHash)...")
    main_deduped, dedup_stats = deduplicate_questions(main_candidates, filter_cfg)
    for rec in main_deduped:
        source_stats[rec["source"]]["after_dedup"] += 1
    print(
        f"Main dedup: {dedup_stats['input']:,} -> {dedup_stats['kept']:,} "
        f"(exact={dedup_stats['dropped_exact']:,} [gold_mismatch={dedup_stats['dropped_exact_gold_mismatch']:,}], "
        f"minhash={dedup_stats['dropped_minhash']:,} [gold_mismatch={dedup_stats['dropped_minhash_gold_mismatch']:,}])"
    )

    trans_deduped: list[dict[str, Any]] = []
    trans_dedup_stats: dict[str, int] | None = None
    if trans_candidates:
        trans_deduped, trans_dedup_stats = deduplicate_questions(trans_candidates, filter_cfg)
        for rec in trans_deduped:
            trans_stats[rec["source"]]["after_dedup"] += 1
        print(
            f"Trans dedup: {trans_dedup_stats['input']:,} -> {trans_dedup_stats['kept']:,} "
            f"(exact={trans_dedup_stats['dropped_exact']:,} [gold_mismatch={trans_dedup_stats['dropped_exact_gold_mismatch']:,}], "
            f"minhash={trans_dedup_stats['dropped_minhash']:,} [gold_mismatch={trans_dedup_stats['dropped_minhash_gold_mismatch']:,}])"
        )

    # Export pre-decontamination public pool questions for Kaggle (main + trans, with pool_role)
    kaggle_questions = build_kaggle_pool_export(main_deduped, trans_deduped)
    _write_jsonl(processed_dir / "pool_questions_for_kaggle.jsonl", kaggle_questions)
    print(f"Exported {len(kaggle_questions):,} pre-decontam questions for Kaggle -> {processed_dir / 'pool_questions_for_kaggle.jsonl'}")

    # 5. Decontamination against data/eval/ (+ local YKS if present + strictly ID-aligned embeddings)
    print("Running decontamination against data/eval/...")
    eval_emb = (
        load_aligned_embeddings(eval_records, args.eval_embeddings, args.eval_embedding_ids)
        if use_semantic_embeddings
        else None
    )
    main_emb = (
        load_aligned_embeddings(main_deduped, args.pool_embeddings, args.pool_embedding_ids)
        if use_semantic_embeddings
        else None
    )
    main_clean, main_contaminated, decontam_stats = check_decontamination(
        main_deduped,
        eval_records,
        decontam_cfg,
        candidate_embeddings=main_emb,
        eval_embeddings=eval_emb,
    )
    for rec in main_clean:
        source_stats[rec["source"]]["after_decontam"] += 1
    print(
        f"Main decontam: kept={len(main_clean):,}, flagged={decontam_stats['flagged_total']:,} "
        f"(ngram={decontam_stats['flagged_ngram']}, num_sig={decontam_stats['flagged_number_signature']}, "
        f"sem={decontam_stats['flagged_semantic']}, manual_review={decontam_stats['flagged_manual_review']})"
    )

    # 6. Translation ablation pool decontamination (uses the same embeddings if provided)
    trans_clean: list[dict[str, Any]] = []
    trans_contaminated: list[dict[str, Any]] = []
    trans_decontam_stats: dict[str, Any] = {
        "flagged_total": 0,
        "flagged_ngram": 0,
        "flagged_number_signature": 0,
        "flagged_semantic": 0,
        "flagged_manual_review": 0,
    }
    if trans_deduped:
        trans_emb = (
            load_aligned_embeddings(trans_deduped, args.pool_embeddings, args.pool_embedding_ids)
            if use_semantic_embeddings
            else None
        )
        trans_clean, trans_contaminated, trans_decontam_stats = check_decontamination(
            trans_deduped,
            eval_records,
            decontam_cfg,
            candidate_embeddings=trans_emb,
            eval_embeddings=eval_emb,
        )
        for rec in trans_clean:
            rec["split"] = "trans_ablation"
            trans_stats[rec["source"]]["after_decontam"] += 1
        print(
            f"Trans decontam: kept={len(trans_clean):,}, flagged={trans_decontam_stats['flagged_total']:,} "
            f"(ngram={trans_decontam_stats['flagged_ngram']}, num_sig={trans_decontam_stats['flagged_number_signature']}, "
            f"sem={trans_decontam_stats['flagged_semantic']}, manual_review={trans_decontam_stats['flagged_manual_review']})"
        )

    # 6b. Optional easy_flags annotation (recomputed locally; tags only, never deletes easy=true records)
    easy_rate_stats: list[dict[str, Any]] | None = None
    easy_keep_fraction = float(filter_cfg.get("easy_keep_fraction", 1.0))
    easy_rel_tol = float(filter_cfg.get("easy_rel_tol", 0.0001))
    easy_max_missing = int(filter_cfg.get("easy_max_missing", 200))
    if args.easy_flags is not None:
        easy_flags = load_easy_flags(args.easy_flags)
        main_clean, trans_clean = apply_easy_flags(
            main_clean,
            easy_flags,
            trans_records=trans_clean,
            easy_rel_tol=easy_rel_tol,
            easy_max_missing=easy_max_missing,
        )
        easy_rate_stats = compute_easy_rate_stats(main_clean)
        tot_raw = sum(int(r["easy_raw"]) for r in easy_rate_stats)
        tot_easy = sum(int(r["easy"]) for r in easy_rate_stats)
        tot_choice_none = sum(int(r["choice_none"]) for r in easy_rate_stats)
        tot_no_flag = sum(int(r["no_flag"]) for r in easy_rate_stats)
        tot_eval = sum(int(r["evaluated"]) for r in easy_rate_stats)
        pct = (100.0 * tot_easy / tot_eval) if tot_eval else 0.0
        print(
            f"Applied easy_flags from {args.easy_flags} (easy_rel_tol={easy_rel_tol:g}, max_missing={easy_max_missing}): "
            f"easy_raw={tot_raw:,} -> easy={tot_easy:,}/{tot_eval:,} ({pct:.2f}%); "
            f"choice_none={tot_choice_none:,}; no_flag={tot_no_flag:,}; easy_keep_fraction={easy_keep_fraction}"
        )

    # 7. Deterministic proportional random splits (cold / rl / val)
    splits = assign_splits(main_clean, splits_cfg)
    split_counts = {k: len(v) for k, v in splits.items()}
    print(f"Splits: cold={split_counts['cold']:,}, rl={split_counts['rl']:,}, val={split_counts['val']:,}")

    # 8. Save processed JSONLs
    _write_jsonl(processed_dir / "pool_cold.jsonl", splits["cold"])
    _write_jsonl(processed_dir / "pool_rl.jsonl", splits["rl"])
    _write_jsonl(processed_dir / "pool_val.jsonl", splits["val"])
    if trans_clean:
        _write_jsonl(processed_dir / "pool_trans.jsonl", trans_clean)

    # 9. Compute cross-tabs, unmapped categories, and save run outputs
    git_hash = _git_hash()
    run_id = args.run_id or f"pool_v1_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(pool_cfg.get("outputs_dir", "outputs/pool")) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    gold_source_counts = dict(Counter(str(r.get("gold_source")) for r in main_clean))
    trans_gold_source_counts = dict(Counter(str(r.get("gold_source")) for r in trans_clean))
    webinstruct_rel_tol = float(base_gm_cfg.get("webinstruct_rel_tol", 0.01))
    gold_trace_audit = compute_gold_trace_disagreement(
        main_clean, webinstruct_rel_tol=webinstruct_rel_tol
    )
    domain_counts = dict(Counter(str(r.get("domain")) for r in main_clean))
    source_domain_map: dict[str, Counter[str]] = defaultdict(Counter)
    unmapped_cat_counts: Counter[str] = Counter()
    for r in main_clean:
        source_domain_map[str(r["source"])][str(r["domain"])] += 1
        if r.get("unmapped_category"):
            unmapped_cat_counts[str(r["unmapped_category"])] += 1
    source_domain_counts = {src: dict(cnt) for src, cnt in source_domain_map.items()}

    summary = {
        "run_id": run_id,
        "git_hash": git_hash,
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pool_config": pool_cfg,
        "splits_config": splits_cfg,
        "yks_present": yks_present,
        "yks_warning": None if yks_present else YKS_PENDING_WARNING,
        "eval_file_hashes_sha256": eval_file_hashes,
        "source_stats": source_stats,
        "translation_stats": trans_stats,
        "dedup_stats": dedup_stats,
        "translation_dedup_stats": trans_dedup_stats,
        "decontam_stats": decontam_stats,
        "translation_decontam_stats": trans_decontam_stats,
        "gold_source_counts": gold_source_counts,
        "gold_trace_audit": gold_trace_audit,
        "raw_ref_audit": raw_ref_audit_rows,
        "translation_gold_source_counts": trans_gold_source_counts,
        "domain_counts": domain_counts,
        "source_domain_counts": source_domain_counts,
        "unmapped_category_counts": dict(unmapped_cat_counts),
        "split_counts": split_counts,
    }
    if easy_rate_stats is not None:
        summary["easy_flags_path"] = str(args.easy_flags)
        summary["easy_keep_fraction"] = easy_keep_fraction
        summary["easy_rel_tol"] = easy_rel_tol
        summary["easy_rate_stats"] = easy_rate_stats
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_jsonl(run_dir / "contaminated.jsonl", main_contaminated + trans_contaminated)
    _write_sample50_markdown(
        run_dir / "sample50_review.md",
        splits["cold"] + splits["val"],
        n=int(pool_cfg.get("sample_review_size", 50)),
        seed=seed,
    )

    # 10. Write tracked Markdown report
    report_md = render_pool_report(
        source_stats=source_stats,
        gold_source_counts=gold_source_counts,
        domain_counts=domain_counts,
        source_domain_counts=source_domain_counts,
        unmapped_category_counts=dict(unmapped_cat_counts),
        easy_rate_stats=easy_rate_stats,
        easy_keep_fraction=easy_keep_fraction if easy_rate_stats is not None else None,
        easy_rel_tol=easy_rel_tol if easy_rate_stats is not None else None,
        split_counts=split_counts,
        eval_file_hashes=eval_file_hashes,
        yks_present=yks_present,
        decontam_stats=decontam_stats,
        dedup_stats=dedup_stats,
        gold_trace_audit=gold_trace_audit,
        raw_ref_audit=raw_ref_audit_rows,
        git_hash=git_hash,
        seed=seed,
        deferred_sources=pool_cfg.get("deferred_sources") or [],
        translation_stats=trans_stats or None,
        translation_dedup_stats=trans_dedup_stats,
        translation_gold_source_counts=trans_gold_source_counts or None,
        translation_decontam_stats=trans_decontam_stats if trans_stats else None,
    )
    report_path = Path(pool_cfg.get("report_path", "reports/pool_report.md"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Wrote {report_path} and {run_dir / 'summary.json'}")
    print(f"Manual review sample (50 questions): {run_dir / 'sample50_review.md'}")


if __name__ == "__main__":
    main()
