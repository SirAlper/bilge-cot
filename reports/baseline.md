# Baseline Değerlendirme Raporu (`reports/baseline.md`)

> Protokol: `transformers>=5`, `repetition_penalty=1.0` (regresyon testi hariç), `generation_config="vllm"`, BOS ekli (`add_bos=True`). GSM8K-TR & yerli set 5-shot Türkçe CoT, MATH-500-TR 4-shot `math_fewshot` (`answer_type=expr`, `math-verify` + Türkçe yedek kurallar), greedy, `max_new_tokens=512`.

## 1. Ana Baseline Tablosu (`repetition_penalty = 1.0`)

| Model | Arka uç | GSM8K-TR sub200 | GSM8K-TR tam | MATH-500-TR | Yerli set (50) |
|---|---|---|---|---|---|
| Bilge-9B-base (few-shot) | mlx / vllm | **61.5%** (n=200, kesilen 6.0%) | **70.4%** (n=1319) | **52.8%** (n=500, kesilen 26.0%) | **66.0%** (n=50) |
| Qwen3-8B-Base (few-shot) | vllm | _bulut / bekliyor_ | **78.7%** (n=1319) | **53.8%** (n=500, kesilen 12.0%) | _bulut / bekliyor_ |
| Qwen3.5-9B-Base (few-shot) | vllm | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ |
| KTS-Bilge-9B-Reasoning | vllm | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ |
| Qwen3-8B (thinking) | vllm | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ |

## 2. Koşu Ayrıntıları ve Metrikler

| Run ID | Model | Arka uç | Set | rp | n | Doğruluk (`acc`) | Ort. Token | TR Oranı | Çıkarılamayan | Kesilen | Git | Seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `bilge9b_base_gsm8k_full_kaggle_2xt4_rp10` | Bilge-9B-base (5-shot) | `vllm` | `gsm8k_tr` | `1.0` | 1319 | **70.4%*** | 78.9 | 99.5% | 0.0% | 1.8% | `ac73bcb` | `0` |
| `bilge9b_base_gsm8k_smoke20_kaggle_2xt4_rp10` | Bilge-9B-base (5-shot) | `vllm` | `gsm8k_tr_sub200_smoke20` | `1.0` | 20 | **65.0%*** | 66.5 | 100.0% | 0.0% | 0.0% | `ac73bcb` | `0` |
| `bilge9b_base_gsm8k_sub200_rp10` | Bilge-9B-base (5-shot) | `mlx` | `gsm8k_tr_sub200` | `1.0` | 200 | **61.5%*** | 96.2 | 99.5% | 0.0% | 6.0% | `3bf3010` | `0` |
| `bilge9b_base_gsm8k_sub50_rp11_regression` | Bilge-9B-base (5-shot) | `mlx` | `gsm8k_tr_sub200_first50` | `1.1` | 50 | **0.0%*** | 416.9 | 98.6% | 0.0% | 76.0% | `3bf3010` | `0` |
| `bilge9b_base_math500_kaggle_2xt4_rp10` | Bilge-9B-base (4-shot) | `vllm` | `math500_tr` | `1.0` | 500 | **52.8%*** | 247.9 | 98.5% | 0.6% | 26.0% | `ac73bcb` | `0` |
| `bilge9b_base_yerli_tr_mini_rp10` | Bilge-9B-base (5-shot) | `mlx` | `yerli_tr_mini` | `1.0` | 50 | **66.0%*** | 78.2 | 99.2% | 0.0% | 0.0% | `3bf3010` | `0` |
| `qwen3_8b_base_gsm8k_full_kaggle_2xt4_rp10` | Qwen3-8B-Base (5-shot) | `vllm` | `gsm8k_tr` | `1.0` | 1319 | **78.7%*** | 94.1 | 99.9% | 0.0% | 0.3% | `a0a7b1a` | `0` |
| `qwen3_8b_base_math500_kaggle_2xt4_rp10` | Qwen3-8B-Base (4-shot) | `vllm` | `math500_tr` | `1.0` | 500 | **53.8%*** | 212.5 | 99.6% | 0.8% | 12.0% | `a0a7b1a` | `0` |

*`rescored_at` ile güncellenmiş `answers.py` üzerinden yeniden puanlanan koşular işaretlidir.

## 3. Arka Uç Tutarlılığı ve Regresyon Testi

- **GSM8K-TR `sub200` aynı 200 ID kıyası (Mac MLX 4-bit+8-bit `lm_head` vs Kaggle 2×T4 vLLM `fp16`):** Mac **123/200** (61.5%) · Kaggle **124/200** (62.0%) · aynı final cevap: **140/200** (70.0%). Alt küme (~%62) ile tam set (%70.4) arasındaki fark 4-bit nicemlemeden değil örneklemden kaynaklanmaktadır (aynı 200 ID'de Mac 123 / Kaggle 124).
- **Regresyon testi (`bilge9b_base_gsm8k_sub50_rp11_regression`, `rp=1.1`, n=50):** aynı ilk 50 soruda `rp=1.0` **62.0% (31/50)** → `rp=1.1` **0.0%** (ort. token: 416.9, kesilen: 76.0%).

## 4. MATH-500-TR Seviye ve Konu Kırılımı (`bilge9b_base_math500_kaggle_2xt4_rp10`)

> Toplam: **52.8%** (n=500), kesilme oranı (`max_new_tokens=512`): **26.0%**, çıkarılamayan: 0.6%, TR oranı: 98.5%.

### Seviye Bazında (Level 1–5)

| Seviye | Soru | Doğru | Doğruluk |
|---|---|---|---|
| Level 1 | 43 | 39 | 90.7% |
| Level 2 | 90 | 67 | 74.4% |
| Level 3 | 105 | 66 | 62.9% |
| Level 4 | 128 | 60 | 46.9% |
| Level 5 | 134 | 32 | 23.9% |

### Konu Bazında (Subject)

| Konu | Soru | Doğru | Doğruluk |
|---|---|---|---|
| Algebra | 124 | 89 | 71.8% |
| Prealgebra | 82 | 57 | 69.5% |
| Number Theory | 62 | 36 | 58.1% |
| Counting & Probability | 38 | 19 | 50.0% |
| Intermediate Algebra | 97 | 33 | 34.0% |
| Geometry | 41 | 13 | 31.7% |
| Precalculus | 56 | 17 | 30.4% |

## 4. MATH-500-TR Seviye ve Konu Kırılımı (`qwen3_8b_base_math500_kaggle_2xt4_rp10`)

> Toplam: **53.8%** (n=500), kesilme oranı (`max_new_tokens=512`): **12.0%**, çıkarılamayan: 0.8%, TR oranı: 99.6%.

### Seviye Bazında (Level 1–5)

| Seviye | Soru | Doğru | Doğruluk |
|---|---|---|---|
| Level 1 | 43 | 40 | 93.0% |
| Level 2 | 90 | 69 | 76.7% |
| Level 3 | 105 | 68 | 64.8% |
| Level 4 | 128 | 65 | 50.8% |
| Level 5 | 134 | 27 | 20.1% |

### Konu Bazında (Subject)

| Konu | Soru | Doğru | Doğruluk |
|---|---|---|---|
| Algebra | 124 | 92 | 74.2% |
| Prealgebra | 82 | 56 | 68.3% |
| Number Theory | 62 | 39 | 62.9% |
| Counting & Probability | 38 | 18 | 47.4% |
| Precalculus | 56 | 20 | 35.7% |
| Geometry | 41 | 14 | 34.1% |
| Intermediate Algebra | 97 | 30 | 30.9% |

## 5. Yerli Türkçe Mini Set Kategori Dağılımı (`bilge9b_base_yerli_tr_mini_rp10`)

| Kategori | Soru | Doğru | Doğruluk |
|---|---|---|---|
| `kesir` | 10 | 7 | 70.0% |
| `mevzuat` | 10 | 5 | 50.0% |
| `para_yazi` | 10 | 8 | 80.0% |
| `saat_sure` | 10 | 4 | 40.0% |
| `ulestirme` | 10 | 9 | 90.0% |
