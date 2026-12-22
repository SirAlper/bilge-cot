"""Shared SFT data loading, SHA-256 verification, contract checks, and step math.

Strictly avoids importing `torch`, `mlx`, `peft`, `unsloth`, or `bitsandbytes`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from bilgecot.chat_template import tokenize_and_mask


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_sha256(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_subset_sha256(jsonl_path: Path, manifest_path: Path) -> str:
    """Verify `jsonl_path` against `manifest.json['output_sha256']`; raise ValueError on mismatch."""
    jpath = Path(jsonl_path)
    mpath = Path(manifest_path)
    if not jpath.is_file():
        raise FileNotFoundError(f"Subset file not found: {jpath}")
    if not mpath.is_file():
        raise FileNotFoundError(f"Manifest file not found: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    expected_map = manifest.get("output_sha256") or {}
    expected = expected_map.get(jpath.name)
    if not expected:
        raise ValueError(f"Manifest {mpath} has no SHA-256 entry for {jpath.name!r}.")
    actual = sha256_file(jpath)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {jpath.name}: expected {expected}, got {actual}."
        )
    return actual


def load_subset_records(
    jsonl_path: Path,
    *,
    manifest_path: Path | None = None,
    verify_sha: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Load subset JSONL and verify SHA-256 against `manifest.json` when enabled."""
    jpath = Path(jsonl_path)
    if verify_sha:
        mpath = Path(manifest_path) if manifest_path is not None else (jpath.parent / "manifest.json")
        digest = verify_subset_sha256(jpath, mpath)
    else:
        digest = sha256_file(jpath)

    rows: list[dict[str, Any]] = []
    with jpath.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if s:
                rows.append(json.loads(s))
    return rows, digest


def validate_disjoint_train_val(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
) -> None:
    """Raise ValueError if any `question_id` overlaps between train and val."""
    train_qids = {str(r.get("question_id") or r.get("id") or "") for r in train_records}
    val_qids = {str(r.get("question_id") or r.get("id") or "") for r in val_records}
    train_qids.discard("")
    val_qids.discard("")
    overlap = sorted(train_qids & val_qids)
    if overlap:
        preview = ", ".join(overlap[:5])
        raise ValueError(
            f"Train/val question_id overlap detected ({len(overlap)} shared, must be disjoint): {preview}"
        )


def prepare_tokenized_examples(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_len: int,
    verify_contract: bool = True,
    pad_token_id: int = 2,
    eos_token_id: int = 1,
    bos_token_id: int = 0,
    template_config_path: str | Path = "configs/template.yaml",
) -> list[dict[str, Any]]:
    """Tokenize subset records via canonical `tokenize_and_mask(train_on='last')` with NO truncation.

    Verifies:
    - `input_ids[0] == bos_token_id` (0)
    - First trained (`labels != -100`) token IDs equal `<think>\\n`
    - Last trained (`labels != -100`) token ID equals `eos_token_id` (1)
    - `len(input_ids) <= max_len` (raises ValueError instead of truncating)
    """
    think_open_ids = list(tokenizer.encode("<think>\n", add_special_tokens=False))
    examples: list[dict[str, Any]] = []

    for rec in records:
        rid = str(rec.get("id") or "")
        messages = rec.get("messages")
        if not messages:
            raise ValueError(f"Record {rid!r} is missing 'messages'.")

        tok_out = tokenize_and_mask(
            tokenizer,
            messages,
            enable_thinking=True,
            max_length=None,  # NEVER silently truncate!
            train_on="last",
            template_config_path=template_config_path,
        )
        input_ids = list(tok_out["input_ids"])
        labels = list(tok_out["labels"])
        attention_mask = list(tok_out["attention_mask"])

        if len(input_ids) > max_len:
            raise ValueError(
                f"Record {rid!r} length ({len(input_ids)}) exceeds max_len ({max_len}); refusing to truncate."
            )

        if verify_contract:
            if not input_ids or input_ids[0] != bos_token_id:
                raise ValueError(
                    f"Record {rid!r} must start with BOS token {bos_token_id}, got {input_ids[:1]}."
                )
            trained_indices = [i for i, y in enumerate(labels) if y != -100]
            if not trained_indices:
                raise ValueError(f"Record {rid!r} has no trained tokens (all labels == -100).")
            first_trained = [input_ids[i] for i in trained_indices[: len(think_open_ids)]]
            if first_trained != think_open_ids:
                raise ValueError(
                    f"Record {rid!r} first trained tokens {first_trained} != '<think>\\n' ({think_open_ids})."
                )
            if labels[trained_indices[-1]] != eos_token_id:
                raise ValueError(
                    f"Record {rid!r} last trained token {labels[trained_indices[-1]]} != eos_token_id ({eos_token_id})."
                )
            if pad_token_id == eos_token_id or pad_token_id == bos_token_id:
                raise ValueError("pad_token_id must differ from bos_token_id and eos_token_id.")

        examples.append(
            {
                "id": rid,
                "question_id": str(rec.get("question_id") or rid),
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
            }
        )

    return examples


def pad_batch(
    examples: list[dict[str, Any]],
    *,
    pad_token_id: int = 2,
) -> dict[str, list[list[int]]]:
    """Right-pad `input_ids` with `pad_token_id` (2), `labels` with `-100`, `attention_mask` with `0`."""
    if not examples:
        return {"input_ids": [], "labels": [], "attention_mask": []}
    max_seq = max(len(ex["input_ids"]) for ex in examples)
    batch_ids: list[list[int]] = []
    batch_labels: list[list[int]] = []
    batch_mask: list[list[int]] = []
    for ex in examples:
        pad_n = max_seq - len(ex["input_ids"])
        batch_ids.append(list(ex["input_ids"]) + [pad_token_id] * pad_n)
        batch_labels.append(list(ex["labels"]) + [-100] * pad_n)
        batch_mask.append(list(ex.get("attention_mask") or [1] * len(ex["input_ids"])) + [0] * pad_n)
    return {
        "input_ids": batch_ids,
        "labels": batch_labels,
        "attention_mask": batch_mask,
    }


def compute_num_update_steps(
    num_examples: int,
    *,
    batch_size: int = 1,
    grad_accum: int = 16,
    epochs: int = 3,
) -> int:
    """Compute exact optimizer update steps across `epochs` (matches `transformers.Trainer`)."""
    if num_examples <= 0 or batch_size <= 0 or grad_accum <= 0 or epochs <= 0:
        return 0
    steps_per_epoch = math.ceil(num_examples / batch_size)
    updates_per_epoch = math.ceil(steps_per_epoch / grad_accum)
    return updates_per_epoch * epochs


def compute_warmup_steps(total_updates: int, *, warmup_ratio: float = 0.03) -> int:
    """Compute cosine-schedule warmup update steps rounded up."""
    if total_updates <= 0 or warmup_ratio <= 0.0:
        return 0
    return int(math.ceil(total_updates * warmup_ratio))
