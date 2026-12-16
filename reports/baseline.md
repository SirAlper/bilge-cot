# Baseline Değerlendirme Raporu (`reports/baseline.md`)

> Protokol: `transformers>=5`, `repetition_penalty=1.0` (regresyon testi hariç), base modelde kendi yazdığımız 5 Türkçe few-shot örneği + greedy + BOS ekli (`max_new_tokens=512`).

## 1. Ana Baseline Tablosu (`repetition_penalty = 1.0`)

| Model | Arka uç | GSM8K-TR sub200 | GSM8K-TR tam | MATH-500-TR | Yerli set (50) |
|---|---|---|---|---|---|
| Bilge-9B-base (5-shot) | mlx / vllm | **61.5%** (n=200) | _bulut / bekliyor_ | _bulut / bekliyor_ | **66.0%** (n=50) |
| KTS-Bilge-9B-Reasoning | mlx / vllm | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ |
| Qwen3-8B (thinking) | vllm | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ |
| Qwen3.5-9B | vllm | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ | _bulut / bekliyor_ |

## 2. Koşu Ayrıntıları ve Metrikler

| Run ID | Model | Set | rp | n | Doğruluk (`acc`) | Ort. Token | TR Oranı | Çıkarılamayan | Kesilen | Git | Seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `bilge9b_base_gsm8k_sub200_rp10` | Bilge-9B-base (5-shot) | `gsm8k_tr_sub200` | `1.0` | 200 | **61.5%** | 96.2 | 99.5% | 0.0% | 6.0% | `3bf3010` | `0` |
| `bilge9b_base_gsm8k_sub50_rp11_regression` | Bilge-9B-base (5-shot) | `gsm8k_tr_sub200_first50` | `1.1` | 50 | **0.0%** | 416.9 | 98.6% | 0.0% | 76.0% | `3bf3010` | `0` |
| `bilge9b_base_yerli_tr_mini_rp10` | Bilge-9B-base (5-shot) | `yerli_tr_mini` | `1.0` | 50 | **66.0%** | 78.2 | 99.2% | 0.0% | 0.0% | `3bf3010` | `0` |

## 3. Regresyon Testi (`repetition_penalty = 1.0` vs `1.1`)

- Aynı ilk 50 soru (`gsm8k_tr_sub200[:50]`, `seed=0`, aynı 5-shot prompt):
  - `rp = 1.0`: **62.0% (31/50)**
  - `rp = 1.1` (`bilge9b_base_gsm8k_sub50_rp11_regression`): **0.0% (0/50)** (ort. token: `416.9`, kesilen: `76.0%`)
- **Sonuç:** Değerlendirme düzeneği `repetition_penalty` ayarına net biçimde duyarlıdır; varsayılan `1.1` değeri sayısal/adım adım akıl yürütmeyi tamamen çökertmektedir.

> **Not (`61.5%` vs literatürdeki `~51–53%`):** `Bilge-9B-base` bu düzenekte `gsm8k_tr_sub200`'de **%61.5 (±3.4% SE)** almıştır. Rastgele 5 doğru çözüm elle kontrol edilmiş ve yanlış pozitif görülmemiştir. Önceki bağımsız ölçümlere göre yüksek çıkmasının olası nedeni temiz Türkçe 5-shot CoT prompt'u, `rp=1.0`, `transformers>=5`, `mlx-lm>=0.31` ve `lm_head=8-bit` kullanımıdır. Kesin tam-set (1.319 soru) ölçümü bulutta vLLM ile alınacaktır.

## 4. Yerli Türkçe Mini Set Kategori Dağılımı (`bilge9b_base_yerli_tr_mini_rp10`)

| Kategori | Soru | Doğru | Doğruluk |
|---|---|---|---|
| `kesir` | 10 | 7 | 70.0% |
| `mevzuat` | 10 | 5 | 50.0% |
| `para_yazi` | 10 | 8 | 80.0% |
| `saat_sure` | 10 | 4 | 40.0% |
| `ulestirme` | 10 | 9 | 90.0% |
