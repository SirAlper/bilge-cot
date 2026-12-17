"""TDD tests for Faz 2: ChatML + <think> template snapshots, multi-turn stripping, and loss mask."""

from __future__ import annotations

from pathlib import Path

import pytest
from transformers import AutoTokenizer

from bilgecot.chat_template import (
    render_chat,
    strip_think_block,
    tokenize_and_mask,
)
from bilgecot.tokenizer_prep import prepare_special_think_tokenizer

LOCAL_BILGE_DIR = Path("models/bilge-9b-4bit-head8")


def test_render_chat_thinking_mode_snapshot() -> None:
    messages = [
        {"role": "user", "content": "4 ile 7'nin çarpımı kaçtır?"},
        {
            "role": "assistant",
            "reasoning_content": "4 * 7 = 28 olarak hesaplanır.",
            "content": "Cevap: 28",
        },
    ]
    out = render_chat(messages, enable_thinking=True, add_generation_prompt=False)
    expected = (
        "<|im_start|>user\n4 ile 7'nin çarpımı kaçtır?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n4 * 7 = 28 olarak hesaplanır.\n</think>\n\nCevap: 28<|im_end|>\n"
    )
    assert out == expected


def test_render_chat_no_think_mode_snapshot() -> None:
    messages = [
        {"role": "user", "content": "Merhaba!"},
        {"role": "assistant", "content": "Merhaba, nasıl yardımcı olabilirim?"},
    ]
    out = render_chat(messages, enable_thinking=False, add_generation_prompt=False)
    expected = (
        "<|im_start|>user\nMerhaba!<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nMerhaba, nasıl yardımcı olabilirim?<|im_end|>\n"
    )
    assert out == expected


def test_render_chat_supports_think_and_no_think_flags() -> None:
    gen_no_think = render_chat(
        [{"role": "user", "content": "/no_think 2 + 2?"}],
        enable_thinking=True,
        add_generation_prompt=True,
    )
    assert gen_no_think.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    gen_think = render_chat(
        [{"role": "user", "content": "/think 2 + 2?"}],
        enable_thinking=False,
        add_generation_prompt=True,
    )
    assert gen_think.endswith("<|im_start|>assistant\n<think>\n")


def test_multi_turn_strips_think_from_earlier_assistant_turns_only() -> None:
    # Case A: inline <think>...</think> in content + reasoning_content on last turn
    messages = [
        {"role": "user", "content": "İlk soru"},
        {
            "role": "assistant",
            "content": "<think>\nBirinci düşünce çıkarılmalı.\n</think>\n\nİlk cevap.",
        },
        {"role": "user", "content": "İkinci soru"},
        {
            "role": "assistant",
            "reasoning_content": "İkinci düşünce kalmalı.",
            "content": "İkinci cevap.",
        },
    ]
    rendered = render_chat(messages, enable_thinking=True, add_generation_prompt=False)
    assert "Birinci düşünce çıkarılmalı." not in rendered
    assert "<|im_start|>assistant\nİlk cevap.<|im_end|>\n" in rendered
    assert (
        "<|im_start|>assistant\n<think>\nİkinci düşünce kalmalı.\n</think>\n\nİkinci cevap.<|im_end|>\n"
        in rendered
    )

    # Case B: add_generation_prompt=True after an earlier assistant turn strips ALL prior think
    messages_gen = [
        {"role": "user", "content": "İlk soru"},
        {
            "role": "assistant",
            "reasoning_content": "Önceki düşünce silinmeli.",
            "content": "İlk cevap.",
        },
        {"role": "user", "content": "Yeni soru"},
    ]
    rendered_gen = render_chat(messages_gen, enable_thinking=True, add_generation_prompt=True)
    assert "Önceki düşünce silinmeli." not in rendered_gen
    assert "<|im_start|>assistant\nİlk cevap.<|im_end|>\n" in rendered_gen
    assert rendered_gen.endswith("<|im_start|>assistant\n<think>\n")


def test_strip_think_block_helper() -> None:
    assert strip_think_block("<think>\nabc\n</think>\n\nSonuç: 5") == "Sonuç: 5"
    assert strip_think_block("Düz cevap") == "Düz cevap"


@pytest.mark.skipif(
    not (LOCAL_BILGE_DIR / "tokenizer.json").is_file(),
    reason="Local Bilge tokenizer not present",
)
def test_tokenize_and_mask_single_bos_and_exact_assistant_span_plain_text() -> None:
    tok = AutoTokenizer.from_pretrained(str(LOCAL_BILGE_DIR))
    messages = [
        {"role": "system", "content": "Matematik asistanısın."},
        {"role": "user", "content": "5 * 6 kaçtır?"},
        {
            "role": "assistant",
            "reasoning_content": "5 * 6 = 30 eder.",
            "content": "Cevap: 30",
        },
    ]
    batch = tokenize_and_mask(tok, messages, enable_thinking=True)
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    assert len(input_ids) == len(labels)

    # Single BOS (<|im_start|>=0) at start — never [0, 0, ...]
    assert input_ids[0] == 0
    assert input_ids[1] != 0

    # Unmasked tokens must decode to EXACTLY the assistant content + <|im_end|>
    unmasked_ids = [tid for tid, lbl in zip(input_ids, labels, strict=True) if lbl != -100]
    assert unmasked_ids[-1] == 1  # <|im_end|> is included in loss
    decoded_unmasked = tok.decode(unmasked_ids, skip_special_tokens=False)
    assert decoded_unmasked == "<think>\n5 * 6 = 30 eder.\n</think>\n\nCevap: 30<|im_end|>"

    # Masked prefix must decode to system + user + <|im_start|>assistant\n
    first_unmasked = next(i for i, lbl in enumerate(labels) if lbl != -100)
    decoded_masked = tok.decode(input_ids[:first_unmasked], skip_special_tokens=False)
    assert decoded_masked == (
        "<|im_start|>system\nMatematik asistanısın.<|im_end|>\n"
        "<|im_start|>user\n5 * 6 kaçtır?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@pytest.mark.skipif(
    not (LOCAL_BILGE_DIR / "tokenizer.json").is_file(),
    reason="Local Bilge tokenizer not present",
)
def test_tokenize_and_mask_multi_turn_and_special_token_mode(tmp_path: Path) -> None:
    special_dir = tmp_path / "special_tok"
    prepare_special_think_tokenizer(LOCAL_BILGE_DIR, special_dir)
    tok = AutoTokenizer.from_pretrained(str(special_dir))

    messages = [
        {"role": "user", "content": "İlk soru"},
        {"role": "assistant", "reasoning_content": "Silinecek", "content": "Birinci yanıt."},
        {"role": "user", "content": "İkinci soru"},
        {
            "role": "assistant",
            "reasoning_content": "Son düşünce.",
            "content": "İkinci yanıt.",
        },
    ]
    def _extract_unmasked_spans(input_ids: list[int], labels: list[int]) -> list[list[int]]:
        spans: list[list[int]] = []
        cur: list[int] = []
        for tid, lbl in zip(input_ids, labels, strict=True):
            if lbl != -100:
                cur.append(tid)
            elif cur:
                spans.append(cur)
                cur = []
        if cur:
            spans.append(cur)
        return spans

    # Default (train_on="last"): ONLY the final assistant turn enters the loss
    batch_last = tokenize_and_mask(tok, messages, enable_thinking=True)
    input_ids = batch_last["input_ids"]
    labels = batch_last["labels"]

    assert input_ids[0] == 0
    assert input_ids[1] != 0
    assert 8 in input_ids and 9 in input_ids

    spans_last = _extract_unmasked_spans(input_ids, labels)
    assert len(spans_last) == 1
    assert (
        tok.decode(spans_last[0], skip_special_tokens=False)
        == "<think>\nSon düşünce.\n</think>\n\nİkinci yanıt.<|im_end|>"
    )

    # train_on="all": both assistant turns enter the loss
    batch_all = tokenize_and_mask(tok, messages, enable_thinking=True, train_on="all")
    spans_all = _extract_unmasked_spans(batch_all["input_ids"], batch_all["labels"])
    assert len(spans_all) == 2
    assert tok.decode(spans_all[0], skip_special_tokens=False) == "Birinci yanıt.<|im_end|>"
    assert (
        tok.decode(spans_all[1], skip_special_tokens=False)
        == "<think>\nSon düşünce.\n</think>\n\nİkinci yanıt.<|im_end|>"
    )

    with pytest.raises(ValueError, match="train_on"):
        tokenize_and_mask(tok, messages, enable_thinking=True, train_on="invalid")
