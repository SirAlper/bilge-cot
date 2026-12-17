"""Embed & lm_head row-norm inspection directly from safetensors slices (no full model load)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open


def dequantize_mlx_affine_rows(
    weight_u32: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    bits: int,
    group_size: int = 64,
) -> np.ndarray:
    """Dequantize selected rows of an MLX affine-quantized matrix into float32."""
    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported affine bit width: {bits}")
    w = np.asarray(weight_u32, dtype=np.uint32)
    s = np.asarray(scales, dtype=np.float32)
    b = np.asarray(biases, dtype=np.float32)

    n = w.shape[0]
    vals_per_u32 = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    shifts = np.arange(vals_per_u32, dtype=np.uint32) * np.uint32(bits)

    unpacked = (w[..., None] >> shifts) & mask  # (N, W, vals_per_u32)
    hidden = w.shape[1] * vals_per_u32
    num_groups = hidden // group_size
    q_grouped = unpacked.reshape(n, num_groups, group_size).astype(np.float32)
    deq = q_grouped * s[..., None] + b[..., None]
    return deq.reshape(n, hidden)


def _locate_tensor_files(model_dir: Path) -> dict[str, Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        return {k: model_dir / v for k, v in idx.get("weight_map", {}).items()}

    single = model_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"No safetensors files found in {model_dir}")
    mapping: dict[str, Path] = {}
    with safe_open(str(single), framework="pt") as f:
        for k in f.keys():
            mapping[k] = single
    return mapping


def _read_rows_tensor(path: Path, key: str, row_indices: list[int], *, as_u32: bool = False) -> np.ndarray:
    import torch

    with safe_open(str(path), framework="pt") as f:
        sl = f.get_slice(key)
        rows = [sl[int(i)] for i in row_indices]
    stacked = torch.stack(rows, dim=0)
    if as_u32:
        # Handle torch.uint32 -> numpy uint32 safely via int32 view if needed
        if stacked.dtype == torch.uint32:
            return stacked.view(torch.int32).cpu().numpy().view(np.uint32)
        return stacked.cpu().numpy().astype(np.uint32)
    return stacked.to(torch.float32).cpu().numpy()


def _extract_matrix_rows(
    weight_map: dict[str, Path],
    prefix: str,
    row_indices: list[int],
    *,
    quant_cfg: dict[str, Any] | None,
) -> tuple[np.ndarray, int | None, int | None]:
    """Read & optionally dequantize `row_indices` for `prefix` ('model.embed_tokens' or 'lm_head')."""
    w_key = f"{prefix}.weight"
    s_key = f"{prefix}.scales"
    b_key = f"{prefix}.biases"
    if w_key not in weight_map:
        raise KeyError(f"Tensor {w_key!r} not found in safetensors")

    if s_key in weight_map and b_key in weight_map:
        # Quantized MLX affine tensor
        sub_q = None
        if isinstance(quant_cfg, dict):
            short_name = prefix.split(".")[-1]
            if isinstance(quant_cfg.get(short_name), dict):
                sub_q = quant_cfg[short_name]
            else:
                sub_q = quant_cfg
        bits = int(sub_q.get("bits", 4)) if isinstance(sub_q, dict) else 4
        group_size = int(sub_q.get("group_size", 64)) if isinstance(sub_q, dict) else 64
        w = _read_rows_tensor(weight_map[w_key], w_key, row_indices, as_u32=True)
        s = _read_rows_tensor(weight_map[s_key], s_key, row_indices, as_u32=False)
        b = _read_rows_tensor(weight_map[b_key], b_key, row_indices, as_u32=False)
        return (
            dequantize_mlx_affine_rows(w, s, b, bits=bits, group_size=group_size),
            bits,
            group_size,
        )

    rows = _read_rows_tensor(weight_map[w_key], w_key, row_indices, as_u32=False)
    return rows, None, None


def _summarize_matrix(
    rows: np.ndarray,
    *,
    inspect_ids: list[int],
    quantized_bits: int | None,
    group_size: int | None,
    outlier_z_threshold: float,
) -> dict[str, Any]:
    norms = np.linalg.norm(rows, axis=-1)
    n_spec = len(inspect_ids)
    spec_norms = norms[:n_spec]
    norm_sample = norms[n_spec:]

    mean = float(np.mean(norm_sample))
    std = float(np.std(norm_sample))
    p5, p50, p95 = [float(x) for x in np.percentile(norm_sample, [5, 50, 95])]
    n_min = float(np.min(norm_sample))
    n_max = float(np.max(norm_sample))

    special_rows: dict[int, dict[str, Any]] = {}
    for idx, tid in enumerate(inspect_ids):
        val = float(spec_norms[idx])
        z = (val - mean) / std if std > 1e-9 else 0.0
        is_out = abs(z) >= outlier_z_threshold or val < p5 * 0.5 or val > p95 * 1.5
        special_rows[int(tid)] = {
            "norm": val,
            "z_score": z,
            "is_outlier": bool(is_out),
            "ratio_to_median": val / p50 if p50 > 1e-9 else 0.0,
        }

    return {
        "quantized_bits": quantized_bits,
        "group_size": group_size,
        "normal_count": int(len(norm_sample)),
        "normal_mean": mean,
        "normal_std": std,
        "normal_min": n_min,
        "normal_p5": p5,
        "normal_p50": p50,
        "normal_p95": p95,
        "normal_max": n_max,
        "special_rows": special_rows,
    }


def _get_git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or "no-commit"
        )
    except Exception:
        return "no-commit"


def analyze_token_rows_from_dir(
    model_dir: str | Path,
    *,
    inspect_ids: list[int] = (0, 1, 8, 9),
    normal_sample_size: int = 1000,
    normal_min_id: int = 256,
    seed: int = 0,
    outlier_z_threshold: float = 2.5,
) -> dict[str, Any]:
    """Inspect L2 norms of `inspect_ids` vs `normal_sample_size` random normal token rows."""
    mdir = Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    vocab_size = int(cfg["vocab_size"])
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))
    quant_cfg = cfg.get("quantization") or cfg.get("quantization_config")

    inspect_list = [int(i) for i in inspect_ids]
    rng = np.random.default_rng(seed)
    pool = np.arange(normal_min_id, vocab_size, dtype=np.int64)
    k = min(int(normal_sample_size), len(pool))
    normal_ids = sorted(int(x) for x in rng.choice(pool, size=k, replace=False))
    all_rows = inspect_list + normal_ids

    weight_map = _locate_tensor_files(mdir)

    embed_rows, embed_bits, embed_gs = _extract_matrix_rows(
        weight_map, "model.embed_tokens", all_rows, quant_cfg=quant_cfg
    )
    embed_stats = _summarize_matrix(
        embed_rows,
        inspect_ids=inspect_list,
        quantized_bits=embed_bits,
        group_size=embed_gs,
        outlier_z_threshold=outlier_z_threshold,
    )

    lm_stats: dict[str, Any] | None = None
    if "lm_head.weight" in weight_map:
        lm_rows, lm_bits, lm_gs = _extract_matrix_rows(
            weight_map, "lm_head", all_rows, quant_cfg=quant_cfg
        )
        lm_stats = _summarize_matrix(
            lm_rows,
            inspect_ids=inspect_list,
            quantized_bits=lm_bits,
            group_size=lm_gs,
            outlier_z_threshold=outlier_z_threshold,
        )

    # Decide if [0, 1] look unused/outlier on either embed_tokens or lm_head
    free_trainable: list[int] = []
    for tid in (0, 1):
        e_out = bool(embed_stats["special_rows"].get(tid, {}).get("is_outlier", False))
        l_out = bool((lm_stats or {}).get("special_rows", {}).get(tid, {}).get("is_outlier", False))
        if e_out or l_out:
            free_trainable.append(tid)

    return {
        "model_dir": str(mdir),
        "vocab_size": vocab_size,
        "tie_word_embeddings": tie_word_embeddings,
        "inspect_ids": inspect_list,
        "normal_sample_size": k,
        "normal_min_id": normal_min_id,
        "seed": seed,
        "outlier_z_threshold": outlier_z_threshold,
        "git_hash": _get_git_hash(),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "embed_tokens": embed_stats,
        "lm_head": lm_stats,
        "recommended_free_tier_trainable_ids": free_trainable,
        "recommended_full_path_trainable_ids": [0, 1, 8, 9],
    }


_TOKEN_LABELS: dict[int, str] = {
    0: "`<|im_start|>`",
    1: "`<|im_end|>`",
    8: "`<|bilge_reserved_special_token_2|>` (tam yol `<think>`)",
    9: "`<|bilge_reserved_special_token_3|>` (tam yol `</think>`)",
}


def render_token_rows_markdown(result: dict[str, Any]) -> str:
    """Render `reports/token_rows.md` with clear quantization disclosure and Faz 6 guidance."""
    emb = result["embed_tokens"]
    lm = result.get("lm_head")

    emb_bits = emb.get("quantized_bits")
    lm_bits = lm.get("quantized_bits") if lm else None
    if emb_bits or lm_bits:
        quant_note = (
            f"Bu ölçümdeki L2 normları doğrudan BF16 ağırlıklardan değil, `{result['model_dir']}` "
            f"safetensors dilimlerinden okunan **{emb_bits}-bit (`embed_tokens`) ve {lm_bits}-bit (`lm_head`) "
            "MLX affine nicemlenmiş tensörlerin dequantize değerlerinden** hesaplanmıştır "
            "(tam model belleğe yüklenmemiştir)."
        )
    else:
        quant_note = (
            f"L2 normları `{result['model_dir']}` safetensors dilimlerinden doğrudan okunmuştur "
            "(tam model belleğe yüklenmemiştir)."
        )

    lines: list[str] = [
        "# Token Satır Normu Kontrolü (`reports/token_rows.md`)",
        "",
        f"> {quant_note}",
        "",
        f"- **Model dizini:** `{result['model_dir']}` · **vocab_size:** `{result['vocab_size']}` · **`tie_word_embeddings`:** `{result['tie_word_embeddings']}`",
        f"- **Normal token örneklemi:** `n={result['normal_sample_size']}` (id `≥ {result['normal_min_id']}`, `seed={result['seed']}`, aykırı eşiği `|z| ≥ {result['outlier_z_threshold']}`)",
        f"- **Git hash:** `{result['git_hash']}` · **Tarih (UTC):** `{result['timestamp_utc']}`",
        "",
    ]

    for title, stats in (("1. `model.embed_tokens`", emb), ("2. `lm_head`", lm)):
        if stats is None:
            continue
        q_str = (
            f"{stats['quantized_bits']}-bit dequantize (group_size={stats['group_size']})"
            if stats.get("quantized_bits")
            else "float / bf16"
        )
        lines.extend([
            f"## {title} ({q_str})",
            "",
            f"- Normal {stats['normal_count']} token L2 normu: "
            f"ort. **{stats['normal_mean']:.4f}** ± **{stats['normal_std']:.4f}** · "
            f"p5={stats['normal_p5']:.4f} · medyan={stats['normal_p50']:.4f} · p95={stats['normal_p95']:.4f} "
            f"(min={stats['normal_min']:.4f}, max={stats['normal_max']:.4f})",
            "",
            "| Token ID | Token | L2 Norm | Medyana Oran | z-skoru | Aykırı mı? |",
            "|---:|---|---:|---:|---:|---|",
        ])
        for tid in result["inspect_ids"]:
            row = stats["special_rows"][tid]
            label = _TOKEN_LABELS.get(tid, f"`id={tid}`")
            flag = "⚠️ Evet" if row["is_outlier"] else "✅ Hayır"
            lines.append(
                f"| `{tid}` | {label} | `{row['norm']:.4f}` | `{row['ratio_to_median']:.3f}×` | `{row['z_score']:+.2f}` | {flag} |"
            )
        lines.append("")

    free_ids = result["recommended_free_tier_trainable_ids"]
    lines.extend([
        "## 3. Faz 6 Eğitim Önerisi (`trainable_token_indices` ve `lm_head`)",
        "",
        f"- **Ücretsiz yol (`think_mode: plain_text`):** "
        + (
            f"Özel sohbet token'ları `{free_ids}` aykırı norm gösterdiği için Faz 6.2'de `trainable_token_indices={free_ids}` ile eğitilmesi önerilir."
            if free_ids
            else "`<|im_start|>` (0) ve `<|im_end|>` (1) satırları normal token norm dağılımı içinde görünüyor; ücretsiz yolda ek embedding eğitimi zorunlu değil (yine de kontrol edilerek LoRA denenebilir)."
        ),
        f"- **Tam yol (`think_mode: special_token`):** `{result['recommended_full_path_trainable_ids']}` satırlarının tamamı eğitilmelidir.",
        f"- **`tie_word_embeddings = {result['tie_word_embeddings']}`:** `embed_tokens` ve `lm_head` ağırlıkları ayrıdır. "
        "PEFT'te `trainable_token_indices` desteği yalnız `embed_tokens` içinse `lm_head` tarafında ilgili satırların da güncellenip güncellenmediği "
        "(gerekirse `modules_to_save=[\"lm_head\"]` veya seçili satır gradyan hook'u) Faz 6.2 öncesi doğrulanmalıdır.",
        "",
    ])
    return "\n".join(lines)
