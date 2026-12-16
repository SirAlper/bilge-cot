"""Run Faz 0 MLX smoke test via `mlx_lm.generate` and log config + git hash + seed + tok/s.

Usage:
    uv run python scripts/smoke_mlx.py [--config configs/smoke_mlx.yaml]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

from bilgecot.inspect_model import (
    collect_env_info,
    load_inspect_config,
    parse_mlx_generate_output,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Faz 0 mlx_lm.generate smoke test.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/smoke_mlx.yaml"),
        help="Path to smoke test YAML config.",
    )
    args = parser.parse_args()

    console = Console()
    cfg = load_inspect_config(args.config)
    rp = float(cfg.get("repetition_penalty", 1.0))
    if abs(rp - 1.0) > 1e-6:
        raise ValueError(f"repetition_penalty must be 1.0 across the project, got {rp}")

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.generate",
        "--model",
        str(cfg["model_path"]),
        "--prompt",
        str(cfg["prompt"]),
        "--max-tokens",
        str(cfg["max_tokens"]),
        "--temp",
        str(cfg["temp"]),
        "--seed",
        str(cfg["seed"]),
        "--verbose",
        "True",
    ]
    if cfg.get("ignore_chat_template", True):
        cmd.append("--ignore-chat-template")

    console.print(f"[bold]Running:[/bold] {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    parsed = parse_mlx_generate_output(proc.stdout)

    env_info = collect_env_info()
    record = {
        "model": cfg.get("model_repo") or cfg["model_path"],
        "model_path": cfg["model_path"],
        "prompt": cfg["prompt"],
        "seed": cfg["seed"],
        "repetition_penalty": rp,
        "config": cfg,
        "git_hash": env_info["git_hash"],
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        **parsed,
    }

    out_dir = Path(cfg.get("output_dir", "outputs/faz0_smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_file = out_dir / f"smoke_{ts}.json"
    latest_file = out_dir / "latest.json"
    payload = json.dumps(record, ensure_ascii=False, indent=2)
    run_file.write_text(payload, encoding="utf-8")
    latest_file.write_text(payload, encoding="utf-8")

    console.print(f"[green]Output:[/green] {parsed['output']}")
    console.print(
        f"Prompt: {parsed['prompt_tokens']} tok ({parsed['prompt_tps']} tok/s) | "
        f"Gen: {parsed['generation_tokens']} tok ({parsed['generation_tps']} tok/s) | "
        f"Peak RAM: {parsed['peak_memory_gb']} GB"
    )
    console.print(f"[dim]Saved run log to {run_file}[/dim]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
