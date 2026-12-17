"""CLI to export a copied Bilge tokenizer with the ChatML + <think> Jinja template."""

from __future__ import annotations

import argparse
from pathlib import Path

from bilgecot.chat_template import load_template_config
from bilgecot.tokenizer_prep import export_tokenizer_with_template


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a copied tokenizer directory with chat_template in tokenizer_config.json."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/template.yaml"),
        help="Path to template YAML config.",
    )
    parser.add_argument(
        "--think-mode",
        choices=("plain_text", "special_token"),
        default=None,
        help="Optional override for think_mode.",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=None,
        help="Optional override for destination directory.",
    )
    args = parser.parse_args()

    cfg = load_template_config(args.config)
    think_mode = args.think_mode or str(cfg.get("think_mode", "plain_text"))
    src_dir = Path(cfg["model_dir"])
    dst_dir = args.dst or Path(cfg["exported_tokenizer_dir"])
    renames_raw = cfg.get("special_token_renames", {8: "<think>", 9: "</think>"})
    renames = {int(k): str(v) for k, v in renames_raw.items()}
    expected_vocab_size = int(cfg.get("expected_vocab_size", 144000))

    out = export_tokenizer_with_template(
        src_dir,
        dst_dir,
        think_mode=think_mode,
        renames=renames,
        expected_vocab_size=expected_vocab_size,
    )
    print(f"Exported tokenizer ({think_mode}) to {out}")


if __name__ == "__main__":
    main()
