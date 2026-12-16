"""Evaluation dataset loading and preparation utilities (data/eval/, eval-only)."""

from __future__ import annotations

import json
import random
import warnings
from pathlib import Path
from typing import Any


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(
    path: str | Path,
    *,
    skip_truncated_last_line: bool = False,
) -> list[dict[str, Any]]:
    """Read a JSONL file.

    When `skip_truncated_last_line=True`, an unparseable trailing non-empty line
    (e.g. from an interrupted write) is skipped with a UserWarning instead of
    crashing; corruption in any earlier line still raises JSONDecodeError.
    """
    p = Path(path)
    raw_lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict[str, Any]] = []
    last_idx = len(raw_lines) - 1
    for idx, line in enumerate(raw_lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if skip_truncated_last_line and idx == last_idx:
                warnings.warn(
                    f"Skipping truncated last JSONL line in {p}: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
                break
            raise
    return rows


def convert_gsm8k_tr_records(raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert BILGEM-AI/GSM8K-TR `test_translated.json` records into unified eval schema."""
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_records):
        q = str(rec.get("question translated") or rec.get("question") or "").strip()
        gold = str(rec.get("gold_answer") or "").strip()
        rows.append(
            {
                "id": f"gsm8k_tr:{idx:04d}",
                "source": "BILGEM-AI/GSM8K-TR",
                "license": "mit",
                "question": q,
                "gold": gold,
                "answer_type": "float",
                "domain": "math",
                "split": "eval",
                "source_line": rec.get("__translation_source_line"),
            }
        )
    return rows


def convert_math500_tr_records(raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert bezir/MATH-500-multilingual `turkish.jsonl` records into unified eval schema."""
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_records):
        rows.append(
            {
                "id": f"math500_tr:{idx:04d}",
                "source": "bezir/MATH-500-multilingual",
                "license": "mit",
                "question": str(rec.get("problem") or "").strip(),
                "gold": str(rec.get("answer") or "").strip(),
                "answer_type": "expr",
                "domain": "math",
                "subject": rec.get("subject"),
                "level": rec.get("level"),
                "unique_id": rec.get("unique_id"),
                "split": "eval",
            }
        )
    return rows


def sample_subset(
    items: list[dict[str, Any]], *, size: int, seed: int = 0
) -> list[dict[str, Any]]:
    """Deterministically sample `size` items preserving sorted index order."""
    if size >= len(items):
        return list(items)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(items)), size))
    return [items[i] for i in indices]


def download_and_prepare_eval_sets(
    eval_dir: str | Path = "data/eval",
    *,
    sub200_size: int = 200,
    sub200_seed: int = 0,
) -> dict[str, int]:
    """Download GSM8K-TR & MATH-500-TR and write all Faz 1 eval JSONL files."""
    from huggingface_hub import hf_hub_download

    from bilgecot.eval.yerli_tr_mini import build_yerli_tr_mini

    out_dir = Path(eval_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. GSM8K-TR (BILGEM-AI)
    gsm_path = hf_hub_download(
        repo_id="BILGEM-AI/GSM8K-TR",
        filename="test_translated.json",
        repo_type="dataset",
    )
    with Path(gsm_path).open("r", encoding="utf-8") as fh:
        gsm_raw = json.load(fh)
    gsm_items = gsm_raw["data"] if isinstance(gsm_raw, dict) else gsm_raw
    gsm_rows = convert_gsm8k_tr_records(gsm_items)
    write_jsonl(out_dir / "gsm8k_tr.jsonl", gsm_rows)

    sub200_rows = sample_subset(gsm_rows, size=sub200_size, seed=sub200_seed)
    write_jsonl(out_dir / "gsm8k_tr_sub200.jsonl", sub200_rows)

    # 2. MATH-500-TR
    math_path = hf_hub_download(
        repo_id="bezir/MATH-500-multilingual",
        filename="turkish.jsonl",
        repo_type="dataset",
    )
    math_raw = read_jsonl(math_path)
    math_rows = convert_math500_tr_records(math_raw)
    write_jsonl(out_dir / "math500_tr.jsonl", math_rows)

    # 3. Yerli Türkçe mini set (50 questions, Python-verified)
    yerli_rows = build_yerli_tr_mini()
    write_jsonl(out_dir / "yerli_tr_mini.jsonl", yerli_rows)

    return {
        "gsm8k_tr": len(gsm_rows),
        "gsm8k_tr_sub200": len(sub200_rows),
        "math500_tr": len(math_rows),
        "yerli_tr_mini": len(yerli_rows),
    }
