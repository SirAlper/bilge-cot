"""CLI wrapper to run an evaluation from a YAML config.

Usage:
    uv run python scripts/run_eval.py configs/eval/gsm8k_tr_sub200_base.yaml [--resume] [--limit N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from bilgecot.eval.run_eval import load_eval_config, run_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Bilge-CoT evaluation from YAML config.")
    parser.add_argument("config", type=Path, help="Path to YAML eval config.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing generations.jsonl.")
    parser.add_argument("--limit", type=int, default=None, help="Optional override on max questions.")
    args = parser.parse_args()

    console = Console()
    cfg = load_eval_config(args.config)
    console.print(
        f"[bold]Starting eval:[/bold] {cfg['run_id']} | model={cfg.get('model_name')} | "
        f"dataset={cfg.get('dataset_name')} | rp={cfg.get('repetition_penalty', 1.0)}"
    )

    correct_so_far = 0

    def _on_progress(idx: int, total: int, rec: dict, skipped: bool) -> None:
        nonlocal correct_so_far
        s0 = (rec.get("samples") or [{}])[0]
        if s0.get("correct"):
            correct_so_far += 1
        if idx % 10 == 0 or idx == total:
            acc_pct = 100.0 * correct_so_far / idx
            tag = "cached" if skipped else f"{s0.get('num_tokens', '?')} tok"
            console.print(
                f"[{idx}/{total}] running_acc={acc_pct:.1f}% ({correct_so_far}/{idx}) | "
                f"last={rec['id']} pred={s0.get('pred')!r} gold={rec['gold']!r} ({tag})"
            )

    summary = run_evaluation(
        cfg,
        resume=args.resume,
        limit=args.limit,
        progress_callback=_on_progress,
    )
    m = summary["metrics"]
    console.print(
        f"[green]Done {summary['run_id']}[/green]: "
        f"acc={m['acc']*100:.2f}% (n={m['num_questions']}), "
        f"mean_tok={m['mean_response_tokens']:.1f}, "
        f"tr_ratio={(m['mean_tr_ratio'] or 0)*100:.1f}%, "
        f"elapsed={summary['elapsed_seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
