"""Prepare Faz 1 evaluation datasets under data/eval/ (eval-only, gitignored).

Usage:
    uv run python scripts/prepare_eval_sets.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from bilgecot.eval.datasets import download_and_prepare_eval_sets


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and prepare Faz 1 eval sets.")
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--sub200-size", type=int, default=200)
    parser.add_argument("--sub200-seed", type=int, default=0)
    args = parser.parse_args()

    console = Console()
    counts = download_and_prepare_eval_sets(
        args.eval_dir,
        sub200_size=args.sub200_size,
        sub200_seed=args.sub200_seed,
    )
    for name, count in counts.items():
        console.print(f"[green]{name}[/green]: {count} questions -> {args.eval_dir / f'{name}.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
