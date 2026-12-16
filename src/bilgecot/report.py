"""Markdown report generator for Faz 1 baseline and regression results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def _fmt_num(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def load_summaries(paths: list[str | Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        if path.is_file():
            out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def render_baseline_markdown(summaries: list[dict[str, Any]]) -> str:
    """Render Faz 1 `reports/baseline.md` from run summary JSON dicts."""
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for s in summaries:
        rp = float(s.get("repetition_penalty", 1.0))
        if abs(rp - 1.0) < 1e-6:
            by_key[(str(s.get("model_name", "")), str(s.get("dataset_name", "")))] = s

    def cell(model: str, ds: str) -> str:
        s = by_key.get((model, ds))
        if not s:
            return "_bulut / bekliyor_"
        m = s.get("metrics") or {}
        n = m.get("num_questions", 0)
        return f"**{_fmt_pct(m.get('acc'))}** (n={n})"

    lines: list[str] = [
        "# Baseline Değerlendirme Raporu (`reports/baseline.md`)",
        "",
        "> Protokol: `transformers>=5`, `repetition_penalty=1.0` (regresyon testi hariç), "
        "base modelde kendi yazdığımız 5 Türkçe few-shot örneği + greedy + BOS ekli (`max_new_tokens=512`).",
        "",
        "## 1. Ana Baseline Tablosu (`repetition_penalty = 1.0`)",
        "",
        "| Model | Arka uç | GSM8K-TR sub200 | GSM8K-TR tam | MATH-500-TR | Yerli set (50) |",
        "|---|---|---|---|---|---|",
        f"| Bilge-9B-base (5-shot) | mlx / vllm | {cell('Bilge-9B-base (5-shot)', 'gsm8k_tr_sub200')} | {cell('Bilge-9B-base (5-shot)', 'gsm8k_tr')} | {cell('Bilge-9B-base (5-shot)', 'math500_tr')} | {cell('Bilge-9B-base (5-shot)', 'yerli_tr_mini')} |",
        f"| KTS-Bilge-9B-Reasoning | mlx / vllm | {cell('KTS-Bilge-9B-Reasoning', 'gsm8k_tr_sub200')} | {cell('KTS-Bilge-9B-Reasoning', 'gsm8k_tr')} | {cell('KTS-Bilge-9B-Reasoning', 'math500_tr')} | {cell('KTS-Bilge-9B-Reasoning', 'yerli_tr_mini')} |",
        f"| Qwen3-8B (thinking) | vllm | {cell('Qwen3-8B (thinking)', 'gsm8k_tr_sub200')} | {cell('Qwen3-8B (thinking)', 'gsm8k_tr')} | {cell('Qwen3-8B (thinking)', 'math500_tr')} | {cell('Qwen3-8B (thinking)', 'yerli_tr_mini')} |",
        f"| Qwen3.5-9B | vllm | {cell('Qwen3.5-9B', 'gsm8k_tr_sub200')} | {cell('Qwen3.5-9B', 'gsm8k_tr')} | {cell('Qwen3.5-9B', 'math500_tr')} | {cell('Qwen3.5-9B', 'yerli_tr_mini')} |",
        "",
        "## 2. Koşu Ayrıntıları ve Metrikler",
        "",
        "| Run ID | Model | Set | rp | n | Doğruluk (`acc`) | Ort. Token | TR Oranı | Çıkarılamayan | Kesilen | Git | Seed |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for s in summaries:
        m = s.get("metrics") or {}
        lines.append(
            f"| `{s.get('run_id')}` | {s.get('model_name')} | `{s.get('dataset_name')}` | "
            f"`{s.get('repetition_penalty')}` | {m.get('num_questions')} | "
            f"**{_fmt_pct(m.get('acc'))}** | {_fmt_num(m.get('mean_response_tokens'))} | "
            f"{_fmt_pct(m.get('mean_tr_ratio'))} | {_fmt_pct(m.get('unextractable_rate'))} | "
            f"{_fmt_pct(m.get('truncated_rate'))} | `{s.get('git_hash')}` | `{s.get('seed')}` |"
        )

    # Regression comparison section if an rp != 1.0 run exists
    reg_runs = [s for s in summaries if abs(float(s.get("repetition_penalty", 1.0)) - 1.0) > 1e-6]
    if reg_runs:
        lines.extend(["", "## 3. Regresyon Testi (`repetition_penalty = 1.0` vs `1.1`)", ""])
        for reg in reg_runs:
            rm = reg.get("metrics") or {}
            lines.append(
                f"- `{reg.get('run_id')}` (`rp={reg.get('repetition_penalty')}`, n={rm.get('num_questions')}): "
                f"**{_fmt_pct(rm.get('acc'))}** (çıkarılamayan: {_fmt_pct(rm.get('unextractable_rate'))}, "
                f"kesilen: {_fmt_pct(rm.get('truncated_rate'))})"
            )

    # Category breakdown for yerli_tr_mini if present
    for s in summaries:
        by_cat = (s.get("metrics") or {}).get("by_category")
        if by_cat:
            lines.extend([
                "",
                f"## 4. Yerli Türkçe Mini Set Kategori Dağılımı (`{s.get('run_id')}`)",
                "",
                "| Kategori | Soru | Doğru | Doğruluk |",
                "|---|---|---|---|",
            ])
            for cat, stats in by_cat.items():
                lines.append(
                    f"| `{cat}` | {stats['n']} | {stats['correct']} | {_fmt_pct(stats['acc'])} |"
                )

    lines.append("")
    return "\n".join(lines)
