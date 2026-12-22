"""TDD tests for Faz 6a shared training data layer (src/bilgecot/train/data.py)."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import pytest


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_sft_rec(tid: str, qid: str, q: str = "2 + 3 kaçtır?", think: str = "2 + 3 = 5 eder.", ans: str = r"\boxed{5}") -> dict:
    return {
        "id": tid,
        "question_id": qid,
        "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"<think>\n{think}\n</think>\n\n{ans}"},
        ],
    }


def test_train_data_module_does_not_import_torch_or_mlx() -> None:
    import bilgecot.train.data as _data_mod  # noqa: F401

    src = Path(_data_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "mlx", "mlx_lm", "peft", "unsloth", "bitsandbytes", "accelerate"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert not (imported & forbidden), f"Forbidden imports in train/data.py: {sorted(imported & forbidden)}"


def test_load_subset_records_verifies_manifest_sha256(tmp_path: Path) -> None:
    from bilgecot.train.data import load_subset_records

    sub_path = tmp_path / "S1K-mid.jsonl"
    content = (json.dumps(_make_sft_rec("r1", "q1"), ensure_ascii=False) + "\n").encode("utf-8")
    sub_path.write_bytes(content)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"output_sha256": {"S1K-mid.jsonl": _sha256_bytes(content)}}),
        encoding="utf-8",
    )

    rows, digest = load_subset_records(sub_path, manifest_path=manifest_path, verify_sha=True)
    assert len(rows) == 1
    assert digest == _sha256_bytes(content)

    # Corrupt file -> MUST raise ValueError
    sub_path.write_bytes(content + b"\n")
    with pytest.raises(ValueError, match="SHA-256|mismatch"):
        load_subset_records(sub_path, manifest_path=manifest_path, verify_sha=True)


def test_prepare_tokenized_examples_contract_and_no_truncation() -> None:
    from transformers import AutoTokenizer

    from bilgecot.train.data import pad_batch, prepare_tokenized_examples

    tok = AutoTokenizer.from_pretrained("models/bilge-9b-tokenizer-plain")
    think_open_ids = list(tok.encode("<think>\n", add_special_tokens=False))
    recs = [
        _make_sft_rec("r1", "q1", think="Önce iki ile üçü toplayalım ve beş bulalım."),
        _make_sft_rec("r2", "q2", q="10 - 4 kaçtır?", think="On eksi dört eşittir altı.", ans=r"\boxed{6}"),
    ]

    examples = prepare_tokenized_examples(recs, tok, max_len=512, verify_contract=True)
    assert len(examples) == 2
    for ex in examples:
        assert ex["input_ids"][0] == 0  # single BOS
        trained_idx = [i for i, y in enumerate(ex["labels"]) if y != -100]
        assert trained_idx, "must have trained tokens"
        first_trained = [ex["input_ids"][i] for i in trained_idx[: len(think_open_ids)]]
        assert first_trained == think_open_ids
        assert ex["labels"][trained_idx[-1]] == 1  # <|im_end|>

    # Pad batch: pad_id=2, pad label=-100, attention_mask=0
    batch = pad_batch(examples, pad_token_id=2)
    max_seq = max(len(ex["input_ids"]) for ex in examples)
    assert len(batch["input_ids"][0]) == max_seq
    assert len(batch["input_ids"][1]) == max_seq
    shorter_idx = 0 if len(examples[0]["input_ids"]) < len(examples[1]["input_ids"]) else 1
    shorter_len = len(examples[shorter_idx]["input_ids"])
    assert all(t == 2 for t in batch["input_ids"][shorter_idx][shorter_len:])
    assert all(y == -100 for y in batch["labels"][shorter_idx][shorter_len:])
    assert all(a == 0 for a in batch["attention_mask"][shorter_idx][shorter_len:])

    # Exceeding max_len MUST raise ValueError (never silently truncate!)
    with pytest.raises(ValueError, match="max_len|exceed"):
        prepare_tokenized_examples(recs, tok, max_len=10, verify_contract=True)


def test_validate_disjoint_train_val_and_step_math() -> None:
    from bilgecot.train.data import (
        compute_num_update_steps,
        compute_warmup_steps,
        validate_disjoint_train_val,
    )

    validate_disjoint_train_val([{"question_id": "q1"}], [{"question_id": "q2"}])
    with pytest.raises(ValueError, match="overlap|disjoint"):
        validate_disjoint_train_val([{"question_id": "q1"}, {"question_id": "q2"}], [{"question_id": "q2"}])

    # 1000 examples, batch 1, grad_accum 16 -> 63 updates/epoch -> 189 updates for 3 epochs
    assert compute_num_update_steps(1000, batch_size=1, grad_accum=16, epochs=3) == 189
    assert compute_num_update_steps(64, batch_size=1, grad_accum=16, epochs=1) == 4
    # 3% warmup rounded up
    assert compute_warmup_steps(189, warmup_ratio=0.03) == 6
    assert compute_warmup_steps(10, warmup_ratio=0.03) == 1
    assert compute_warmup_steps(100, warmup_ratio=0.0) == 0
