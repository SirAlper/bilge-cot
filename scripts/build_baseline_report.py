"""Build reports/baseline.md from all outputs/eval/*/summary.json files.

Usage:
    uv run python scripts/build_baseline_report.py [--eval-root outputs/eval] [--output reports/baseline.md]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from bilgecot.eval.rescore import compute_matched_subset_comparison
from bilgecot.report import load_summaries, render_baseline_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description="Render reports/baseline.md from eval summaries.")
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--output", type=Path, default=Path("reports/baseline.md"))
    args = parser.parse_args()

    console = Console()
    summary_paths = sorted(args.eval_root.glob("*/summary.json"))
    summaries = load_summaries(list(summary_paths))

    matched_sub200 = None
    mac_sub200 = args.eval_root / "bilge9b_base_gsm8k_sub200_rp10" / "generations.jsonl"
    kaggle_full = args.eval_root / "bilge9b_base_gsm8k_full_kaggle_2xt4_rp10" / "generations.jsonl"
    if mac_sub200.is_file() and kaggle_full.is_file():
        matched_sub200 = compute_matched_subset_comparison(mac_sub200, kaggle_full)

    md = render_baseline_markdown(summaries, matched_sub200=matched_sub200)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    console.print(f"[green]Wrote {args.output}[/green] from {len(summaries)} run summaries.")
    if matched_sub200:
        console.print(
            f"[cyan]Matched sub200 ({matched_sub200['matched_count']} IDs):[/cyan] "
            f"Mac={matched_sub200['left_correct']} vs Kaggle={matched_sub200['right_correct']} "
            f"(same_pred={matched_sub200['same_pred']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
