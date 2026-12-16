"""Build reports/baseline.md from all outputs/eval/*/summary.json files.

Usage:
    uv run python scripts/build_baseline_report.py [--eval-root outputs/eval] [--output reports/baseline.md]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from bilgecot.report import load_summaries, render_baseline_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description="Render reports/baseline.md from eval summaries.")
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--output", type=Path, default=Path("reports/baseline.md"))
    args = parser.parse_args()

    console = Console()
    summary_paths = sorted(args.eval_root.glob("*/summary.json"))
    summaries = load_summaries(list(summary_paths))
    md = render_baseline_markdown(summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    console.print(f"[green]Wrote {args.output}[/green] from {len(summaries)} run summaries.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
