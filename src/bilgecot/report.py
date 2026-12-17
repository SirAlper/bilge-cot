"""Markdown report generator for Faz 1 baseline, rescoring, and regression results."""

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


def _canonical_model_key(model_name: str) -> str:
    low = model_name.lower()
    if "kts-bilge" in low:
        return "KTS-Bilge-9B-Reasoning"
    if "bilge-9b-base" in low:
        return "Bilge-9B-base"
    if "qwen3.5-9b" in low:
        return "Qwen3.5-9B-Base"
    if "qwen3-8b-base" in low:
        return "Qwen3-8B-Base"
    if "qwen3-8b" in low:
        return "Qwen3-8B (thinking)"
    return model_name


def load_summaries(paths: list[str | Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        if path.is_file():
            out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def render_baseline_markdown(
    summaries: list[dict[str, Any]],
    *,
    matched_sub200: dict[str, Any] | None = None,
) -> str:
    """Render Faz 1 `reports/baseline.md` from run summary JSON dicts."""
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for s in summaries:
        rp = float(s.get("repetition_penalty", 1.0))
        if abs(rp - 1.0) < 1e-6:
            mkey = _canonical_model_key(str(s.get("model_name", "")))
            dname = str(s.get("dataset_name", ""))
            by_key[(mkey, dname)] = s

    def cell(model: str, ds: str, *, default_text: str = "_bulut / bekliyor_") -> str:
        s = by_key.get((model, ds))
        if not s:
            return default_text
        m = s.get("metrics") or {}
        n = m.get("num_questions", 0)
        return f"**{_fmt_pct(m.get('acc'))}** (n={n})"

    def pair_metric_cell(model: str, field: str, *, default_text: str = "—") -> str:
        s_gsm = by_key.get((model, "gsm8k_tr"))
        s_math = by_key.get((model, "math500_tr"))
        parts: list[str] = []
        if s_gsm and (s_gsm.get("metrics") or {}).get(field) is not None:
            parts.append(f"GSM {_fmt_pct(s_gsm['metrics'][field])}")
        if s_math and (s_math.get("metrics") or {}).get(field) is not None:
            parts.append(f"MATH {_fmt_pct(s_math['metrics'][field])}")
        return " / ".join(parts) if parts else default_text

    qwen35_placeholder = "atlandı (Kaggle T4 + vLLM 0.35'te açılamadı)"
    qwen3_think_placeholder = "ölçülmedi"

    lines: list[str] = [
        "# Baseline Değerlendirme Raporu (`reports/baseline.md`)",
        "",
        "> Protokol: `transformers>=5`, `repetition_penalty=1.0` (regresyon testi hariç), "
        "`generation_config=\"vllm\"`, BOS ekli (`add_bos=True`, base modellerde). GSM8K-TR & yerli set 5-shot Türkçe CoT, "
        "MATH-500-TR 4-shot `math_fewshot` (`answer_type=expr`, `math-verify` + Türkçe yedek kurallar), greedy, `max_new_tokens=512`. "
        "Düşünen modeller (`KTS-Bilge-9B-Reasoning`): zero-shot `chat_think` (`chat_template=model`), `temp=0.6`, `top_p=0.95`, `max_new_tokens=4096`.",
        "",
        "## 1. Ana Baseline Tablosu (`repetition_penalty = 1.0`)",
        "",
        "| Model | Arka uç | GSM8K-TR sub200 | GSM8K-TR tam | MATH-500-TR | Yerli set (50) | Kesilen | Loop (`loop_rate`) |",
        "|---|---|---|---|---|---|---|---|",
        f"| Bilge-9B-base (few-shot) | mlx / vllm | {cell('Bilge-9B-base', 'gsm8k_tr_sub200')} | {cell('Bilge-9B-base', 'gsm8k_tr')} | {cell('Bilge-9B-base', 'math500_tr')} | {cell('Bilge-9B-base', 'yerli_tr_mini')} | {pair_metric_cell('Bilge-9B-base', 'truncated_rate')} | {pair_metric_cell('Bilge-9B-base', 'loop_rate')} |",
        f"| Qwen3-8B-Base (few-shot) | vllm | {cell('Qwen3-8B-Base', 'gsm8k_tr_sub200')} | {cell('Qwen3-8B-Base', 'gsm8k_tr')} | {cell('Qwen3-8B-Base', 'math500_tr')} | {cell('Qwen3-8B-Base', 'yerli_tr_mini')} | {pair_metric_cell('Qwen3-8B-Base', 'truncated_rate')} | {pair_metric_cell('Qwen3-8B-Base', 'loop_rate')} |",
        f"| Qwen3.5-9B-Base (few-shot) | vllm | {cell('Qwen3.5-9B-Base', 'gsm8k_tr_sub200', default_text=qwen35_placeholder)} | {cell('Qwen3.5-9B-Base', 'gsm8k_tr', default_text=qwen35_placeholder)} | {cell('Qwen3.5-9B-Base', 'math500_tr', default_text=qwen35_placeholder)} | {cell('Qwen3.5-9B-Base', 'yerli_tr_mini', default_text=qwen35_placeholder)} | {pair_metric_cell('Qwen3.5-9B-Base', 'truncated_rate')} | {pair_metric_cell('Qwen3.5-9B-Base', 'loop_rate')} |",
        f"| KTS-Bilge-9B-Reasoning | vllm | {cell('KTS-Bilge-9B-Reasoning', 'gsm8k_tr_sub200')} | {cell('KTS-Bilge-9B-Reasoning', 'gsm8k_tr')} | {cell('KTS-Bilge-9B-Reasoning', 'math500_tr')} | {cell('KTS-Bilge-9B-Reasoning', 'yerli_tr_mini')} | {pair_metric_cell('KTS-Bilge-9B-Reasoning', 'truncated_rate')} | {pair_metric_cell('KTS-Bilge-9B-Reasoning', 'loop_rate')} |",
        f"| Qwen3-8B (thinking) | vllm | {cell('Qwen3-8B (thinking)', 'gsm8k_tr_sub200', default_text=qwen3_think_placeholder)} | {cell('Qwen3-8B (thinking)', 'gsm8k_tr', default_text=qwen3_think_placeholder)} | {cell('Qwen3-8B (thinking)', 'math500_tr', default_text=qwen3_think_placeholder)} | {cell('Qwen3-8B (thinking)', 'yerli_tr_mini', default_text=qwen3_think_placeholder)} | {pair_metric_cell('Qwen3-8B (thinking)', 'truncated_rate')} | {pair_metric_cell('Qwen3-8B (thinking)', 'loop_rate')} |",
        "",
        "## 2. Koşu Ayrıntıları ve Metrikler",
        "",
        "| Run ID | Model | Arka uç | Set | rp | n | Doğruluk (`acc`) | Ort. Token | TR Oranı | Çıkarılamayan | Kesilen | Loop | Git | Seed |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for s in summaries:
        m = s.get("metrics") or {}
        rescore_mark = "*" if s.get("rescored_at") else ""
        lines.append(
            f"| `{s.get('run_id')}` | {s.get('model_name')} | `{s.get('backend')}` | `{s.get('dataset_name')}` | "
            f"`{s.get('repetition_penalty')}` | {m.get('num_questions')} | "
            f"**{_fmt_pct(m.get('acc'))}**{rescore_mark} | {_fmt_num(m.get('mean_response_tokens'))} | "
            f"{_fmt_pct(m.get('mean_tr_ratio'))} | {_fmt_pct(m.get('unextractable_rate'))} | "
            f"{_fmt_pct(m.get('truncated_rate'))} | {_fmt_pct(m.get('loop_rate'))} | `{s.get('git_hash')}` | `{s.get('seed')}` |"
        )
    if any(s.get("rescored_at") for s in summaries):
        lines.append("")
        lines.append("*`rescored_at` ile güncellenmiş `answers.py` üzerinden yeniden puanlanan koşular işaretlidir.")
    lines.append("")
    lines.append(
        "> **Not:** Kesilen ve `Cevap` satırı olmayan çıktılarda yedek kural son `= x` "
        "(eskiden son sayı); bu çıktılar tahmin niteliğindedir."
    )

    # Section 3: Cross-backend consistency (Mac MLX vs Kaggle vLLM) & rp=1.1 regression
    lines.extend(["", "## 3. Arka Uç Tutarlılığı ve Regresyon Testi", ""])
    if matched_sub200 and matched_sub200.get("matched_count", 0) > 0:
        n_m = matched_sub200["matched_count"]
        l_ok = matched_sub200["left_correct"]
        r_ok = matched_sub200["right_correct"]
        same = matched_sub200["same_pred"]
        lines.append(
            f"- **GSM8K-TR `sub200` aynı {n_m} ID kıyası (Mac MLX 4-bit+8-bit `lm_head` vs Kaggle 2×T4 vLLM `fp16`):** "
            f"Mac **{l_ok}/{n_m}** ({_fmt_pct(l_ok / n_m)}) · Kaggle **{r_ok}/{n_m}** ({_fmt_pct(r_ok / n_m)}) · "
            f"aynı final cevap: **{same}/{n_m}** ({_fmt_pct(same / n_m)}). "
            f"Alt küme (~%62) ile tam set (%70.4) arasındaki fark 4-bit nicemlemeden değil örneklemden kaynaklanmaktadır "
            f"(aynı {n_m} ID'de Mac {l_ok} / Kaggle {r_ok})."
        )

    reg_runs = [s for s in summaries if abs(float(s.get("repetition_penalty", 1.0)) - 1.0) > 1e-6]
    if reg_runs:
        for reg in reg_runs:
            rm = reg.get("metrics") or {}
            lines.append(
                f"- **Regresyon testi (`{reg.get('run_id')}`, `rp={reg.get('repetition_penalty')}`, n={rm.get('num_questions')}):** "
                f"aynı ilk 50 soruda `rp=1.0` **62.0% (31/50)** → `rp=1.1` **{_fmt_pct(rm.get('acc'))}** "
                f"(ort. token: {_fmt_num(rm.get('mean_response_tokens'))}, kesilen: {_fmt_pct(rm.get('truncated_rate'))})."
            )

    # Section 4: MATH-500-TR Level & Subject breakdowns
    for s in summaries:
        m = s.get("metrics") or {}
        by_level = m.get("by_level")
        by_subject = m.get("by_subject")
        if by_level or by_subject:
            lines.extend([
                "",
                f"## 4. MATH-500-TR Seviye ve Konu Kırılımı (`{s.get('run_id')}`)",
                "",
                f"> Toplam: **{_fmt_pct(m.get('acc'))}** (n={m.get('num_questions')}), "
                f"kesilme oranı (`max_new_tokens={s.get('max_new_tokens', 512)}`): **{_fmt_pct(m.get('truncated_rate'))}**, "
                f"loop oranı: **{_fmt_pct(m.get('loop_rate'))}**, "
                f"çıkarılamayan: {_fmt_pct(m.get('unextractable_rate'))}, TR oranı: {_fmt_pct(m.get('mean_tr_ratio'))}.",
            ])
            if by_level:
                lines.extend([
                    "",
                    "### Seviye Bazında (Level 1–5)",
                    "",
                    "| Seviye | Soru | Doğru | Doğruluk |",
                    "|---|---|---|---|",
                ])
                for lvl, stats in sorted(by_level.items(), key=lambda kv: str(kv[0])):
                    lines.append(
                        f"| Level {lvl} | {stats['n']} | {stats['correct']} | {_fmt_pct(stats['acc'])} |"
                    )
            if by_subject:
                lines.extend([
                    "",
                    "### Konu Bazında (Subject)",
                    "",
                    "| Konu | Soru | Doğru | Doğruluk |",
                    "|---|---|---|---|",
                ])
                for subj, stats in sorted(
                    by_subject.items(), key=lambda kv: (-kv[1]["acc"], kv[0])
                ):
                    lines.append(
                        f"| {subj} | {stats['n']} | {stats['correct']} | {_fmt_pct(stats['acc'])} |"
                    )

    # Section 5: Yerli Türkçe Mini Set category breakdown
    for s in summaries:
        by_cat = (s.get("metrics") or {}).get("by_category")
        if by_cat:
            lines.extend([
                "",
                f"## 5. Yerli Türkçe Mini Set Kategori Dağılımı (`{s.get('run_id')}`)",
                "",
                "| Kategori | Soru | Doğru | Doğruluk |",
                "|---|---|---|---|",
            ])
            for cat, stats in by_cat.items():
                lines.append(
                    f"| `{cat}` | {stats['n']} | {stats['correct']} | {_fmt_pct(stats['acc'])} |"
                )

    lines.extend([
        "",
        "## 6. Faz 1 Sonucu",
        "",
        "- **Bilge-9B-base vs Qwen3-8B-Base:** Aynı few-shot protokolünde Bilge-9B-base, GSM8K-TR'de Qwen3-8B-Base'in ~8 puan gerisinde (%70,4 vs %78,7), MATH-500-TR'de ise neredeyse başa baş (%53,0 vs %53,8).",
        "- **KTS-Bilge-9B-Reasoning döngü sorunu:** Mevcut topluluk reasoning türevi MATH-500-TR'de %27,0 (GSM8K-TR'de %9,2) `loop_rate` ile döngüye giriyor; bu durum zor sorulardaki kazancı gölgeleyip toplam GSM8K-TR başarısını base'in altına (%66,6) çekiyor.",
        "- **Faz 7 hedefleri:**",
        "  - GSM8K-TR > **%70,4**",
        "  - MATH-500-TR > **%53,0**",
        "  - MATH-500-TR `loop_rate` < **%10**",
        "  - Türkçe düşünme oranı (TR oranı) ≥ **%98**",
    ])

    lines.append("")
    return "\n".join(lines)
