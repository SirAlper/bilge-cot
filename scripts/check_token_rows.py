"""CLI entry point for Faz 2 Step 0: embed_tokens & lm_head row-norm inspection.

Usage:
    uv run python scripts/check_token_rows.py [--config configs/template.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from rich.console import Console

from bilgecot.token_rows import analyze_token_rows_from_dir, render_token_rows_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect embed_tokens & lm_head row norms from safetensors.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/template.yaml"),
        help="Path to Faz 2 template YAML config.",
    )
    args = parser.parse_args()

    console = Console()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    result = analyze_token_rows_from_dir(
        cfg["model_dir"],
        inspect_ids=list(cfg.get("inspect_token_ids", [0, 1, 8, 9])),
        normal_sample_size=int(cfg.get("normal_sample_size", 1000)),
        normal_min_id=int(cfg.get("normal_min_id", 256)),
        seed=int(cfg.get("seed", 0)),
        outlier_z_threshold=float(cfg.get("outlier_z_threshold", 2.5)),
    )
    md = render_token_rows_markdown(result)
    out_path = Path(cfg.get("output_report", "reports/token_rows.md"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    console.print(f"[green]Wrote {out_path}[/green]")
    console.print(
        f"Recommended free-tier trainable_token_indices: {result['recommended_free_tier_trainable_ids']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
