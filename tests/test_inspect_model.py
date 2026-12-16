"""Unit tests for Faz 0 model inspection logic (written TDD-first)."""

from __future__ import annotations

from pathlib import Path
import json

from bilgecot.inspect_model import (
    analyze_config,
    analyze_generation_config,
    analyze_reasoning_template,
    analyze_tokenizer_files,
    format_bytes_gb,
    inspect_local_model_dir,
    parse_mlx_generate_output,
    render_model_facts_markdown,
)


def test_analyze_config_reads_standard_fields() -> None:
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 144000,
        "tie_word_embeddings": True,
        "max_position_embeddings": 40960,
        "rope_theta": 1000000.0,
        "hidden_size": 4096,
        "num_hidden_layers": 36,
    }
    res = analyze_config(cfg, expected_vocab_size=144000, expected_rope_theta=1_000_000.0)
    assert res["tie_word_embeddings"] is True
    assert res["max_position_embeddings"] == 40960
    assert res["rope_theta"] == 1_000_000.0
    assert res["rope_theta_matches"] is True
    assert res["vocab_size_matches"] is True


def test_analyze_config_reads_transformers_v5_rope_parameters() -> None:
    cfg = {
        "model_type": "qwen3",
        "vocab_size": 144000,
        "tie_word_embeddings": False,
        "max_position_embeddings": 40960,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
    }
    res = analyze_config(cfg, expected_vocab_size=144000, expected_rope_theta=1_000_000.0)
    assert res["rope_theta"] == 1_000_000.0
    assert res["rope_theta_matches"] is True
    assert res["tie_word_embeddings"] is False


def test_analyze_generation_config_flags_non_unit_repetition_penalty() -> None:
    gen_cfg = {
        "repetition_penalty": 1.1,
        "do_sample": True,
        "temperature": 0.7,
        "bos_token_id": 0,
        "eos_token_id": 1,
    }
    res = analyze_generation_config(gen_cfg, required_repetition_penalty=1.0)
    assert res["repetition_penalty"] == 1.1
    assert res["needs_rp_override"] is True

    clean_cfg = {"repetition_penalty": 1.0}
    res_clean = analyze_generation_config(clean_cfg, required_repetition_penalty=1.0)
    assert res_clean["needs_rp_override"] is False


def test_analyze_tokenizer_files_verifies_special_token_ids() -> None:
    tok_cfg = {
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|pad|>",
        "chat_template": None,
        "added_tokens_decoder": {
            "0": {"content": "<|im_start|>", "special": True},
            "1": {"content": "<|im_end|>", "special": True},
            "2": {"content": "<|pad|>", "special": True},
            "6": {"content": "<tool_call>", "special": True},
            "8": {"content": "<|bilge_reserved_special_token_2|>", "special": True},
            "9": {"content": "<|bilge_reserved_special_token_3|>", "special": True},
        },
    }
    tok_json = {
        "added_tokens": [
            {"id": 0, "content": "<|im_start|>", "special": True},
            {"id": 1, "content": "<|im_end|>", "special": True},
            {"id": 2, "content": "<|pad|>", "special": True},
            {"id": 6, "content": "<tool_call>", "special": True},
            {"id": 8, "content": "<|bilge_reserved_special_token_2|>", "special": True},
            {"id": 9, "content": "<|bilge_reserved_special_token_3|>", "special": True},
        ],
        "model": {"vocab": {"a": 10, "b": 11}},
    }
    expected = {
        0: "<|im_start|>",
        1: "<|im_end|>",
        2: "<|pad|>",
        6: "<tool_call>",
        8: "<|bilge_reserved_special_token_2|>",
        9: "<|bilge_reserved_special_token_3|>",
    }
    res = analyze_tokenizer_files(tok_cfg, tok_json, expected_special_tokens=expected)
    assert res["has_chat_template"] is False
    assert res["bos_token"] == "<|im_start|>"
    assert res["eos_token"] == "<|im_end|>"
    assert res["pad_token"] == "<|pad|>"
    assert res["all_expected_tokens_match"] is True
    assert res["reserved_token_count"] == 2
    assert res["has_think_special_token"] is False


def test_analyze_tokenizer_files_detects_mismatch() -> None:
    tok_cfg = {
        "added_tokens_decoder": {
            "8": {"content": "<think>", "special": True},
        }
    }
    res = analyze_tokenizer_files(
        tok_cfg,
        tokenizer_json=None,
        expected_special_tokens={8: "<|bilge_reserved_special_token_2|>"},
    )
    assert res["all_expected_tokens_match"] is False
    assert res["token_checks"][8]["actual"] == "<think>"
    assert res["token_checks"][8]["matches"] is False
    assert res["has_think_special_token"] is True


def test_analyze_reasoning_template_distinguishes_plain_text_vs_special_token() -> None:
    tok_cfg = {
        "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n<think>\n</think>{% endfor %}",
        "added_tokens_decoder": {
            "0": {"content": "<|im_start|>", "special": True},
            "1": {"content": "<|im_end|>", "special": True},
        },
    }
    res = analyze_reasoning_template(tok_cfg, tokenizer_json=None)
    assert res["has_chat_template"] is True
    assert res["template_mentions_think"] is True
    assert res["think_is_special_token"] is False
    assert res["encoding_style"] == "plain_text_tag"


def test_format_bytes_gb() -> None:
    assert format_bytes_gb(5_368_709_120) == "5.00 GB"
    assert format_bytes_gb(None) == "bilinmiyor"


def test_render_model_facts_markdown_includes_sections() -> None:
    md = render_model_facts_markdown(
        base_repo="BILGEM-AI/Bilge-9B-base",
        base_status={"accessible": False, "error": "401 Unauthorized"},
        ref_repo="AlperKTS/KTS-Bilge-9B-Reasoning",
        ref_status={
            "accessible": True,
            "reasoning_template": {
                "has_chat_template": True,
                "template_mentions_think": True,
                "think_is_special_token": False,
                "encoding_style": "plain_text_tag",
                "chat_template": "<think></think>",
            },
        },
        mlx_candidates=[
            {
                "repo_id": "mesutfelat/Bilge-9B-base-mlx-4bit",
                "total_bytes": 5_900_000_000,
                "downloads": 42,
                "likes": 5,
                "notes": "4-bit + 8-bit lm_head",
            }
        ],
        env_info={"transformers": "5.0.0", "mlx_lm": "0.25.0", "python": "3.12.15"},
    )
    assert "# Model Ön Kontrol Raporu" in md
    assert "BILGEM-AI/Bilge-9B-base" in md
    assert "401 Unauthorized" in md
    assert "AlperKTS/KTS-Bilge-9B-Reasoning" in md
    assert "mesutfelat/Bilge-9B-base-mlx-4bit" in md
    assert "plain_text_tag" in md


def test_inspect_local_model_dir_reads_metadata(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "vocab_size": 144000,
                "tie_word_embeddings": False,
                "max_position_embeddings": 40960,
                "rope_theta": 1000000,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<|im_start|>",
                "eos_token": "<|im_end|>",
                "pad_token": "<|pad|>",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": [
                    {"id": 0, "content": "<|im_start|>", "special": True},
                    {"id": 1, "content": "<|im_end|>", "special": True},
                    {"id": 2, "content": "<|pad|>", "special": True},
                    {"id": 6, "content": "<tool_call>", "special": True},
                    {"id": 8, "content": "<|bilge_reserved_special_token_2|>", "special": True},
                    {"id": 9, "content": "<|bilge_reserved_special_token_3|>", "special": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"repetition_penalty": 1.1}),
        encoding="utf-8",
    )

    res = inspect_local_model_dir(
        tmp_path,
        expected_vocab_size=144000,
        expected_rope_theta=1_000_000.0,
        required_repetition_penalty=1.0,
        expected_special_tokens={
            0: "<|im_start|>",
            1: "<|im_end|>",
            2: "<|pad|>",
            6: "<tool_call>",
            8: "<|bilge_reserved_special_token_2|>",
            9: "<|bilge_reserved_special_token_3|>",
        },
    )
    assert res["accessible"] is True
    assert res["config"]["tie_word_embeddings"] is False
    assert res["tokenizer"]["all_expected_tokens_match"] is True
    assert res["generation_config"]["needs_rp_override"] is True


def test_parse_mlx_generate_output_extracts_text_and_metrics() -> None:
    sample = """==========
 Ankara'dır. Ankara, 13 Ekim 1923 tarihinde başkent olmuştur.
==========
Prompt: 5 tokens, 42.150 tokens-per-sec
Generation: 18 tokens, 24.780 tokens-per-sec
Peak memory: 5.412 GB
"""
    parsed = parse_mlx_generate_output(sample)
    assert "Ankara'dır" in parsed["output"]
    assert parsed["prompt_tokens"] == 5
    assert parsed["prompt_tps"] == 42.15
    assert parsed["generation_tokens"] == 18
    assert parsed["generation_tps"] == 24.78
    assert parsed["peak_memory_gb"] == 5.412

