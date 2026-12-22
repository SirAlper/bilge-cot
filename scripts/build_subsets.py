"""CLI to build Faz 5 free-path subsets under data/processed/subsets/v1/ (no model, seconds)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bilgecot.data.subsets import (
    build_all_subsets,
    load_subsets_config,
    render_subsets_report_md,
)


def _git_hash() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        if not sha:
            return "unknown"
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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
    parser = argparse.ArgumentParser(description="Build Faz 5 free-path SFT subsets.")
    parser.add_argument("--config", type=Path, default=Path("configs/subsets.yaml"))
    args = parser.parse_args()

    cfg = load_subsets_config(args.config)
    inputs = cfg["inputs"]
    outputs = cfg["outputs"]
    version = str(cfg.get("version", "v1"))
    seed = int(cfg.get("seed", 0))

    in_paths = {
        "sft_all": Path(inputs["sft_all"]),
        "sft_trans": Path(inputs["sft_trans"]),
        "sft_val": Path(inputs["sft_val"]),
    }
    input_hashes = {k: _sha256_file(p) for k, p in in_paths.items()}

    sft_all = _load_jsonl(in_paths["sft_all"])
    sft_trans = _load_jsonl(in_paths["sft_trans"])
    sft_val = _load_jsonl(in_paths["sft_val"])

    result = build_all_subsets(sft_all, sft_trans, sft_val, cfg)
    subsets = result["subsets"]

    out_dir = Path(outputs["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    output_hashes: dict[str, str] = {}
    output_counts: dict[str, int] = {}
    for name, rows in subsets.items():
        out_path = out_dir / f"{name}.jsonl"
        _write_jsonl(out_path, rows)
        output_hashes[f"{name}.jsonl"] = _sha256_file(out_path)
        output_counts[name] = len(rows)

    git_hash = _git_hash()
    manifest = {
        "version": version,
        "git_hash": git_hash,
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
        "counts": output_counts,
        "cleaning_stats": result["cleaning_stats"],
        "eligibility_stats": result["eligibility_stats"],
        "val_shortfall": result["val_shortfall"],
        "match_pairs": result["match_pairs"],
    }
    manifest_path = Path(outputs["manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    report_md = render_subsets_report_md(
        subsets=subsets,
        eligibility_stats=result["eligibility_stats"],
        cleaning_stats=result["cleaning_stats"],
        match_pairs=result["match_pairs"],
        val_shortfall=result["val_shortfall"],
        git_hash=git_hash,
        seed=seed,
        version=version,
    )
    report_path = Path(outputs["report_md"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    print(f"Built {len(subsets)} subsets under {out_dir}: {output_counts}")
    print(f"Wrote {manifest_path} and {report_path}")


if __name__ == "__main__":
    main()
