"""Faz 2 tokenizer utilities: plain_text verification, special_token prep (full path), and template export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from bilgecot.chat_template import get_jinja_template, render_chat

TOKENIZER_FILENAMES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def _contains_subsequence(seq: list[int], sub: list[int]) -> bool:
    if not sub or len(sub) > len(seq):
        return False
    end = len(seq) - len(sub) + 1
    for i in range(end):
        if seq[i : i + len(sub)] == sub:
            return True
    return False


def verify_plain_text_think_delimiters(
    tokenizer: Any,
    sample_pairs: list[tuple[str, str, str]],
) -> dict[str, Any]:
    """Verify fixed plain-text delimiters '<think>\\n' and '\\n</think>\\n\\n' tokenize consistently.

    In BPE, the leading '\\n' of '\\n</think>\\n\\n' merges with preceding punctuation (e.g. '.\\n'),
    while the opening '<think>\\n' and closing '</think>\\n\\n' token sequences remain invariant
    across diverse reasoning and answer contents.
    """
    open_ids = list(tokenizer.encode("<think>\n", add_special_tokens=False))
    close_ids = list(tokenizer.encode("</think>\n\n", add_special_tokens=False))

    open_ok = True
    close_ok = True
    per_sample: list[dict[str, Any]] = []
    for idx, (question, think, answer) in enumerate(sample_pairs):
        rendered = render_chat(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "reasoning_content": think, "content": answer},
            ],
            enable_thinking=True,
            add_generation_prompt=False,
        )
        has_literal_open = "<think>\n" in rendered
        has_literal_close = "\n</think>\n\n" in rendered
        full_ids = list(tokenizer.encode(rendered, add_special_tokens=False))
        has_open = has_literal_open and _contains_subsequence(full_ids, open_ids)
        has_close = has_literal_close and _contains_subsequence(full_ids, close_ids)
        if not has_open:
            open_ok = False
        if not has_close:
            close_ok = False
        per_sample.append(
            {
                "idx": idx,
                "has_open_seq": has_open,
                "has_close_seq": has_close,
                "num_tokens": len(full_ids),
            }
        )

    return {
        "open_delimiter": "<think>\n",
        "close_delimiter": "</think>\n\n",
        "close_text_delimiter": "\n</think>\n\n",
        "open_token_ids": open_ids,
        "close_token_ids": close_ids,
        "all_open_consistent": open_ok,
        "all_close_consistent": close_ok,
        "samples": per_sample,
    }


def _copy_tokenizer_files(src_dir: Path, dst_dir: Path) -> None:
    if src_dir.resolve() == dst_dir.resolve():
        raise ValueError("Refusing to overwrite original tokenizer directory in-place.")
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in TOKENIZER_FILENAMES:
        src_file = src_dir / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst_dir / fname)


def prepare_special_think_tokenizer(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    renames: dict[int, str] | None = None,
    expected_vocab_size: int = 144000,
) -> dict[str, Any]:
    """Full-path utility: rename reserved IDs 8 -> '<think>', 9 -> '</think>' in a copied tokenizer.

    Updates `added_tokens`, `model.vocab` (if mapped there), and `added_tokens_decoder`
    (if present in tokenizer_config.json) without changing vocab_size (144,000).
    """
    src = Path(src_dir)
    dst = Path(dst_dir)
    _copy_tokenizer_files(src, dst)

    mapping = {int(k): str(v) for k, v in (renames or {8: "<think>", 9: "</think>"}).items()}

    # 1. Update tokenizer.json
    tok_json_path = dst / "tokenizer.json"
    tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))

    old_by_id: dict[int, str] = {}
    for entry in tok_data.get("added_tokens", []):
        tid = int(entry["id"])
        if tid in mapping:
            old_by_id[tid] = str(entry["content"])
            entry["content"] = mapping[tid]
            entry["special"] = False

    if set(old_by_id.keys()) != set(mapping.keys()):
        missing = set(mapping.keys()) - set(old_by_id.keys())
        raise ValueError(f"Expected reserved token IDs not found in added_tokens: {sorted(missing)}")

    # Update model.vocab if the old reserved strings also exist in vocab dict
    model_vocab = (tok_data.get("model") or {}).get("vocab")
    if isinstance(model_vocab, dict):
        for tid, old_str in old_by_id.items():
            if old_str in model_vocab and int(model_vocab[old_str]) == tid:
                del model_vocab[old_str]
                model_vocab[mapping[tid]] = tid

    tok_json_path.write_text(
        json.dumps(tok_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. Update tokenizer_config.json if added_tokens_decoder is present
    tok_cfg_path = dst / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        decoder = tok_cfg.get("added_tokens_decoder")
        if isinstance(decoder, dict):
            for tid, new_str in mapping.items():
                key = str(tid)
                if key in decoder and isinstance(decoder[key], dict):
                    decoder[key]["content"] = new_str
                    decoder[key]["special"] = False
        tok_cfg_path.write_text(
            json.dumps(tok_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # Verify vocab size remained unchanged
    vocab_len = len(model_vocab) if isinstance(model_vocab, dict) else None
    added_len = len(tok_data.get("added_tokens", []))
    total_size = vocab_len if vocab_len is not None else added_len
    if vocab_len is not None and vocab_len != expected_vocab_size:
        raise ValueError(
            f"Vocab size changed unexpectedly: got {vocab_len}, expected {expected_vocab_size}"
        )

    return {
        "dst_dir": str(dst),
        "vocab_size": total_size,
        "renamed": {tid: {"from": old_by_id[tid], "to": mapping[tid]} for tid in sorted(mapping)},
    }


def export_tokenizer_with_template(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    think_mode: str = "plain_text",
    renames: dict[int, str] | None = None,
    expected_vocab_size: int = 144000,
) -> Path:
    """Export a copy of the tokenizer with `chat_template` written into `tokenizer_config.json`.

    Never modifies `src_dir`. Supports `think_mode="plain_text"` (default, free tier)
    and `think_mode="special_token"` (full path, renames IDs 8 & 9).
    """
    src = Path(src_dir)
    dst = Path(dst_dir)
    if think_mode == "special_token":
        prepare_special_think_tokenizer(
            src,
            dst,
            renames=renames,
            expected_vocab_size=expected_vocab_size,
        )
    elif think_mode == "plain_text":
        _copy_tokenizer_files(src, dst)
    else:
        raise ValueError(f"Unsupported think_mode: {think_mode!r}")

    tok_cfg_path = dst / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}
    tok_cfg["chat_template"] = get_jinja_template()
    tok_cfg_path.write_text(
        json.dumps(tok_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dst
