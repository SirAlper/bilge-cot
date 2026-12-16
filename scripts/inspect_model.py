"""CLI entry point for Faz 0 model metadata inspection.

Usage:
    uv run python scripts/inspect_model.py [--config configs/model_inspect.yaml] [--smoke-json outputs/faz0_smoke/latest.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console

from bilgecot.inspect_model import (
    collect_env_info,
    inspect_hf_repo,
    inspect_local_model_dir,
    load_inspect_config,
    render_model_facts_markdown,
    search_mlx_candidates,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Bilge-9B metadata and MLX candidates.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/model_inspect.yaml"),
        help="Path to inspection YAML config.",
    )
    parser.add_argument(
        "--skip-mlx-search",
        action="store_true",
        help="Skip searching HF Hub for community MLX repos.",
    )
    parser.add_argument(
        "--smoke-json",
        type=Path,
        default=None,
        help="Optional JSON file from scripts/smoke_mlx.py to embed in the report.",
    )
    args = parser.parse_args()

    console = Console()
    cfg = load_inspect_config(args.config)
    expected_tokens = {int(k): str(v) for k, v in cfg["expected_special_tokens"].items()}
    env_info = collect_env_info()

    base_repo = str(cfg["base_model"])
    ref_repo = str(cfg["reference_reasoning_model"])

    console.print(f"[bold]Inspecting base model:[/bold] {base_repo}")
    base_status = inspect_hf_repo(
        base_repo,
        expected_vocab_size=int(cfg["expected_vocab_size"]),
        expected_rope_theta=float(cfg["expected_rope_theta"]),
        required_repetition_penalty=float(cfg["required_repetition_penalty"]),
        expected_special_tokens=expected_tokens,
        is_reference_reasoning=False,
    )

    local_mlx_status = None
    local_mlx_label = None
    if cfg.get("local_mlx_model"):
        local_path = Path(cfg["local_mlx_model"])
        if local_path.is_dir():
            local_mlx_label = f"{cfg.get('local_mlx_repo', local_path)} (`{local_path}`)"
            console.print(f"[bold]Inspecting local MLX model:[/bold] {local_path}")
            local_mlx_status = inspect_local_model_dir(
                local_path,
                expected_vocab_size=int(cfg["expected_vocab_size"]),
                expected_rope_theta=float(cfg["expected_rope_theta"]),
                required_repetition_penalty=float(cfg["required_repetition_penalty"]),
                expected_special_tokens=expected_tokens,
            )

    console.print(f"[bold]Inspecting reference reasoning model:[/bold] {ref_repo}")
    ref_status = inspect_hf_repo(
        ref_repo,
        expected_vocab_size=int(cfg["expected_vocab_size"]),
        expected_rope_theta=float(cfg["expected_rope_theta"]),
        required_repetition_penalty=float(cfg["required_repetition_penalty"]),
        expected_special_tokens=expected_tokens,
        is_reference_reasoning=True,
    )

    mlx_candidates = []
    if not args.skip_mlx_search:
        console.print("[bold]Searching HF Hub for Bilge-9B MLX conversions...[/bold]")
        mlx_candidates = search_mlx_candidates(list(cfg.get("mlx_search_queries", [])))

    smoke_benchmark = None
    smoke_path = args.smoke_json or Path("outputs/faz0_smoke/latest.json")
    if smoke_path.is_file():
        smoke_benchmark = json.loads(smoke_path.read_text(encoding="utf-8"))

    report_md = render_model_facts_markdown(
        base_repo=base_repo,
        base_status=base_status,
        ref_repo=ref_repo,
        ref_status=ref_status,
        mlx_candidates=mlx_candidates,
        env_info=env_info,
        local_mlx_label=local_mlx_label,
        local_mlx_status=local_mlx_status,
        smoke_benchmark=smoke_benchmark,
    )

    out_path = Path(cfg["output_report"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_md, encoding="utf-8")
    console.print(f"[green]Wrote report to {out_path}[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
