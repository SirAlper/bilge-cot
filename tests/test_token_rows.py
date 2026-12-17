"""TDD tests for Faz 2 Step 0: embed_tokens & lm_head row-norm inspection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from bilgecot.token_rows import (
    analyze_token_rows_from_dir,
    dequantize_mlx_affine_rows,
    render_token_rows_markdown,
)


def _pack_mlx_affine(
    mat: np.ndarray, *, bits: int, group_size: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack float32 matrix (N, D) into MLX affine quantized (weight_u32, scales_f32, biases_f32)."""
    n, d = mat.shape
    assert d % group_size == 0
    num_groups = d // group_size
    grouped = mat.reshape(n, num_groups, group_size)
    mins = grouped.min(axis=-1)
    maxs = grouped.max(axis=-1)
    qmax = (1 << bits) - 1
    scales = np.where(maxs > mins, (maxs - mins) / qmax, 1.0).astype(np.float32)
    biases = mins.astype(np.float32)
    q = np.clip(
        np.round((grouped - biases[..., None]) / scales[..., None]), 0, qmax
    ).astype(np.uint32)

    vals_per_u32 = 32 // bits
    q_packed_view = q.reshape(n, d // vals_per_u32, vals_per_u32)
    packed = np.zeros((n, d // vals_per_u32), dtype=np.uint32)
    for i in range(vals_per_u32):
        packed |= q_packed_view[..., i] << (i * bits)
    return packed, scales, biases


def test_dequantize_mlx_affine_rows_4bit_and_8bit_roundtrip() -> None:
    rng = np.random.default_rng(0)
    mat = rng.normal(0.0, 0.5, size=(12, 128)).astype(np.float32)

    for bits, tol in ((4, 0.2), (8, 0.02)):
        w, s, b = _pack_mlx_affine(mat, bits=bits, group_size=64)
        recon = dequantize_mlx_affine_rows(w, s, b, bits=bits, group_size=64)
        assert recon.shape == mat.shape
        assert np.max(np.abs(recon - mat)) < tol


def test_analyze_token_rows_detects_outlier_unused_special_tokens(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    vocab = 320
    dim = 128
    # Normal tokens have norm ~ sqrt(128) * 0.1 ≈ 1.13
    embed = rng.normal(0.0, 0.1, size=(vocab, dim)).astype(np.float32)
    lm_head = rng.normal(0.0, 0.1, size=(vocab, dim)).astype(np.float32)
    # Make id 0 & 1 tiny (unused/near-zero) and id 8 & 9 huge outliers
    embed[0] = 0.001
    embed[1] = 0.001
    lm_head[0] = 0.001
    lm_head[1] = 0.001
    embed[8] = 1.0
    lm_head[9] = 1.0

    # Save as float32/bfloat16 safetensors (also exercises unquantized path)
    save_file(
        {
            "model.embed_tokens.weight": torch.from_numpy(embed).to(torch.bfloat16),
            "lm_head.weight": torch.from_numpy(lm_head).to(torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "config.json").write_text(
        '{"vocab_size": 320, "tie_word_embeddings": false}', encoding="utf-8"
    )

    result = analyze_token_rows_from_dir(
        tmp_path,
        inspect_ids=[0, 1, 8, 9],
        normal_sample_size=50,
        normal_min_id=20,
        seed=0,
        outlier_z_threshold=2.5,
    )
    assert result["tie_word_embeddings"] is False
    assert result["embed_tokens"]["special_rows"][0]["is_outlier"] is True
    assert result["embed_tokens"]["special_rows"][1]["is_outlier"] is True
    assert result["lm_head"]["special_rows"][0]["is_outlier"] is True
    assert 0 in result["recommended_free_tier_trainable_ids"]
    assert 1 in result["recommended_free_tier_trainable_ids"]

    md = render_token_rows_markdown(result)
    assert "# Token Satır Normu Kontrolü" in md
    assert "tie_word_embeddings" in md
    assert "trainable_token_indices" in md


def test_analyze_token_rows_handles_quantized_mlx_safetensors(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    vocab = 128
    dim = 128
    embed = rng.normal(0.0, 0.15, size=(vocab, dim)).astype(np.float32)
    lm_head = rng.normal(0.0, 0.15, size=(vocab, dim)).astype(np.float32)

    ew, es, eb = _pack_mlx_affine(embed, bits=4, group_size=64)
    lw, ls, lb = _pack_mlx_affine(lm_head, bits=8, group_size=64)

    save_file(
        {
            "model.embed_tokens.weight": torch.from_numpy(ew.view(np.int32)).view(torch.uint32),
            "model.embed_tokens.scales": torch.from_numpy(es).to(torch.bfloat16),
            "model.embed_tokens.biases": torch.from_numpy(eb).to(torch.bfloat16),
            "lm_head.weight": torch.from_numpy(lw.view(np.int32)).view(torch.uint32),
            "lm_head.scales": torch.from_numpy(ls).to(torch.bfloat16),
            "lm_head.biases": torch.from_numpy(lb).to(torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "config.json").write_text(
        '{"vocab_size": 128, "tie_word_embeddings": false, '
        '"quantization": {"bits": 4, "group_size": 64, "lm_head": {"bits": 8, "group_size": 64}}}',
        encoding="utf-8",
    )

    result = analyze_token_rows_from_dir(
        tmp_path,
        inspect_ids=[0, 1, 8, 9],
        normal_sample_size=40,
        normal_min_id=16,
        seed=0,
    )
    assert result["embed_tokens"]["quantized_bits"] == 4
    assert result["lm_head"]["quantized_bits"] == 8
    md = render_token_rows_markdown(result)
    assert "4-bit" in md
    assert "8-bit" in md
    assert "dequantize" in md.lower()
