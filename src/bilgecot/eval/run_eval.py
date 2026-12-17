"""Single entry point for running Faz 1+ evaluations from YAML configs."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from bilgecot.answers import answers_equal, extract_answer
from bilgecot.eval.backends import GenerationBackend, build_backend
from bilgecot.eval.datasets import read_jsonl, write_jsonl
from bilgecot.eval.metrics import compute_eval_metrics
from bilgecot.eval.prompts import build_prompt, default_stop_sequences, prompt_metadata


def load_eval_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config: {config_path}")
    return cfg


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


def run_evaluation(
    cfg: dict[str, Any],
    *,
    backend_override: GenerationBackend | None = None,
    resume: bool = False,
    limit: int | None = None,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Run evaluation described by `cfg`, saving meta.json, generations.jsonl, and summary.json."""
    rp = float(cfg.get("repetition_penalty", 1.0))
    allow_non_unit_rp = bool(cfg.get("allow_non_unit_rp", False))
    if abs(rp - 1.0) > 1e-6 and not allow_non_unit_rp:
        raise ValueError(
            f"repetition_penalty must be 1.0 (got {rp}). "
            "Set allow_non_unit_rp: true ONLY for the Faz 1 regression test."
        )

    run_id = str(cfg["run_id"])
    output_root = Path(cfg.get("output_root", "outputs/eval"))
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset_rows = read_jsonl(cfg["dataset_path"])
    effective_limit = limit if limit is not None else cfg.get("limit")
    if effective_limit is not None:
        dataset_rows = dataset_rows[: int(effective_limit)]

    prompt_mode = str(cfg.get("prompt_mode", "base_fewshot"))
    stop_sequences = list(
        cfg.get("stop_sequences") or default_stop_sequences(prompt_mode)
    )
    max_new_tokens = int(cfg.get("max_new_tokens", 512))
    temperature = float(cfg.get("temperature", 0.0))
    top_p = float(cfg.get("top_p", 1.0))
    seed = int(cfg.get("seed", 0))
    num_samples = int(cfg.get("num_samples", 1))
    add_bos = bool(cfg.get("add_bos", prompt_mode in {"base_fewshot", "math_fewshot"}))
    chunk_size = int(cfg.get("chunk_size", 128))
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    cfg_answer_type = cfg.get("answer_type")
    chat_template = cfg.get("chat_template")
    system_prompt = cfg.get("system_prompt")
    enable_thinking = bool(cfg.get("enable_thinking", prompt_mode == "chat_think"))
    k_values = tuple(int(k) for k in cfg.get("k_values", [1]))

    gen_path = run_dir / "generations.jsonl"
    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume and gen_path.is_file():
        raw_nonempty = sum(
            1
            for line in gen_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        loaded_rows = read_jsonl(gen_path, skip_truncated_last_line=True)
        for rec in loaded_rows:
            existing_by_id[str(rec["id"])] = rec
        if len(loaded_rows) < raw_nonempty:
            # Rewrite cleanly so subsequent appends never concatenate onto a partial tail
            write_jsonl(gen_path, loaded_rows)

    meta = {
        "run_id": run_id,
        "git_hash": _get_git_hash(),
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "prompt_protocol": prompt_metadata(prompt_mode),
        "config": cfg,
    }
    (run_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    backend: GenerationBackend | None = backend_override
    if backend is None:
        need_any = any(str(row["id"]) not in existing_by_id for row in dataset_rows)
        if need_any:
            backend = build_backend(
                str(cfg["backend"]),
                str(cfg["model_path"]),
                **dict(cfg.get("backend_kwargs") or {}),
            )

    records: list[dict[str, Any]] = []
    t0 = time.monotonic()

    pending_pairs: list[tuple[int, dict[str, Any]]] = [
        (idx, row)
        for idx, row in enumerate(dataset_rows, start=1)
        if str(row["id"]) not in existing_by_id
    ]

    mode = "a" if (resume and gen_path.is_file()) else "w"
    use_batch = bool(
        pending_pairs
        and backend is not None
        and getattr(backend, "supports_batch", False)
        and hasattr(backend, "generate_batch")
    )

    if use_batch:
        assert backend is not None
        new_by_id: dict[str, dict[str, Any]] = {}
        with gen_path.open(mode, encoding="utf-8") as out_fh:
            for start in range(0, len(pending_pairs), chunk_size):
                chunk = pending_pairs[start : start + chunk_size]
                chunk_prompts = [
                    build_prompt(
                        str(row["question"]),
                        mode=prompt_mode,
                        system_prompt=system_prompt,
                        enable_thinking=enable_thinking,
                        chat_template=chat_template,
                        tokenizer=getattr(backend, "tokenizer", None),
                    )
                    for _, row in chunk
                ]
                batch_outputs = backend.generate_batch(  # type: ignore[attr-defined]
                    chunk_prompts,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=rp,
                    stop_sequences=stop_sequences,
                    seed=seed,
                    add_bos=add_bos,
                    num_samples=num_samples,
                )
                for (orig_idx, row), sample_results in zip(chunk, batch_outputs, strict=True):
                    qid = str(row["id"])
                    answer_type = cfg_answer_type or row.get("answer_type")
                    gold = str(row["gold"])
                    samples = []
                    for s_idx, res in enumerate(sample_results):
                        pred = extract_answer(res.text, answer_type=answer_type)
                        is_correct = answers_equal(pred, gold, answer_type=answer_type)
                        samples.append(
                            {
                                "sample_idx": s_idx,
                                "text": res.text,
                                "pred": pred,
                                "correct": is_correct,
                                "num_tokens": res.num_tokens,
                                "finish_reason": res.finish_reason,
                                "generation_tps": res.generation_tps,
                            }
                        )
                    rec = {
                        "id": qid,
                        "question": row["question"],
                        "gold": gold,
                        "answer_type": answer_type,
                        "category": row.get("category"),
                        "steps": row.get("steps"),
                        "level": row.get("level"),
                        "subject": row.get("subject"),
                        "samples": samples,
                    }
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    new_by_id[qid] = rec
                    if progress_callback:
                        progress_callback(orig_idx, len(dataset_rows), rec, False)
                out_fh.flush()

        for idx, row in enumerate(dataset_rows, start=1):
            qid = str(row["id"])
            if qid in existing_by_id:
                rec = existing_by_id[qid]
                records.append(rec)
                if progress_callback:
                    progress_callback(idx, len(dataset_rows), rec, True)
            else:
                records.append(new_by_id[qid])
    else:
        with gen_path.open(mode, encoding="utf-8") as out_fh:
            for idx, row in enumerate(dataset_rows, start=1):
                qid = str(row["id"])
                if qid in existing_by_id:
                    rec = existing_by_id[qid]
                    records.append(rec)
                    if progress_callback:
                        progress_callback(idx, len(dataset_rows), rec, True)
                    continue

                assert backend is not None
                prompt = build_prompt(
                    str(row["question"]),
                    mode=prompt_mode,
                    system_prompt=system_prompt,
                    enable_thinking=enable_thinking,
                    chat_template=chat_template,
                    tokenizer=getattr(backend, "tokenizer", None),
                )
                answer_type = cfg_answer_type or row.get("answer_type")
                gold = str(row["gold"])

                samples = []
                for s_idx in range(num_samples):
                    res = backend.generate(
                        prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        repetition_penalty=rp,
                        stop_sequences=stop_sequences,
                        seed=seed + idx * 1000 + s_idx,
                        add_bos=add_bos,
                    )
                    pred = extract_answer(res.text, answer_type=answer_type)
                    is_correct = answers_equal(pred, gold, answer_type=answer_type)
                    samples.append(
                        {
                            "sample_idx": s_idx,
                            "text": res.text,
                            "pred": pred,
                            "correct": is_correct,
                            "num_tokens": res.num_tokens,
                            "finish_reason": res.finish_reason,
                            "generation_tps": res.generation_tps,
                        }
                    )

                rec = {
                    "id": qid,
                    "question": row["question"],
                    "gold": gold,
                    "answer_type": answer_type,
                    "category": row.get("category"),
                    "steps": row.get("steps"),
                    "level": row.get("level"),
                    "subject": row.get("subject"),
                    "samples": samples,
                }
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_fh.flush()
                records.append(rec)
                if progress_callback:
                    progress_callback(idx, len(dataset_rows), rec, False)

    elapsed_sec = time.monotonic() - t0
    tokenizer = getattr(backend, "tokenizer", None) if backend is not None else None
    metrics = compute_eval_metrics(
        records,
        k_values=k_values,
        tokenizer=tokenizer,
        compute_tr_ratio=bool(cfg.get("compute_tr_ratio", True)),
        expect_think_close=(prompt_mode == "chat_think" and enable_thinking),
    )

    summary = {
        "run_id": run_id,
        "model_name": cfg.get("model_name", cfg.get("model_path")),
        "backend": cfg.get("backend"),
        "dataset_name": cfg.get("dataset_name"),
        "prompt_mode": prompt_mode,
        "repetition_penalty": rp,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "git_hash": meta["git_hash"],
        "timestamp_utc": meta["timestamp_utc"],
        "elapsed_seconds": round(elapsed_sec, 2),
        "metrics": metrics,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
