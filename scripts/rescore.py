"""Offline rescore CLI: re-extract & re-grade existing generations.jsonl without loading a model.

Usage:
    uv run python scripts/rescore.py outputs/eval/bilge9b_base_math500_kaggle_2xt4_rp10
    uv run python scripts/rescore.py --all
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from bilgecot.eval.rescore import rescore_run


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rescore existing evaluation generations.jsonl with updated answers.py."
    )
    parser.add_argument(
        "run_dirs",
        nargs="*",
        type=Path,
        help="One or more run directories under outputs/eval/.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Rescore every run directory under --eval-root.",
    )
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument(
        "--skip-tr-ratio",
        action="store_true",
        help="Reuse existing mean_tr_ratio instead of recomputing with lingua.",
    )
    args = parser.parse_args()

    console = Console()
    targets: list[Path] = list(args.run_dirs)
    if args.all:
        targets = sorted(p.parent for p in args.eval_root.glob("*/generations.jsonl"))

    if not targets:
        console.print("[yellow]No run directories specified. Pass paths or --all.[/yellow]")
        return 1

    for rdir in targets:
        res = rescore_run(rdir, compute_tr_ratio=not args.skip_tr_ratio)
        m = res["metrics"]
        prev = res.get("previous_acc")
        prev_str = f"{prev * 100:.2f}%" if isinstance(prev, (int, float)) else "n/a"
        new_str = f"{m['acc'] * 100:.2f}%"
        extra = []
        if "by_level" in m:
            extra.append(f"levels={len(m['by_level'])}")
        if "by_subject" in m:
            extra.append(f"subjects={len(m['by_subject'])}")
        extra_str = f" ({', '.join(extra)})" if extra else ""
        console.print(
            f"[green]{rdir.name}[/green]: {prev_str} -> [bold]{new_str}[/bold] "
            f"(n={m['num_questions']}, trunc={m['truncated_rate']*100:.1f}%){extra_str}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
