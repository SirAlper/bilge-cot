# Faz 5: Alt Kümeler Raporu (`reports/subsets.md` — `v1`)

- **Git hash:** `8a09fbd-dirty` · **Seed:** `0` · **Sürüm:** `v1` · **Yol:** ücretsiz (`≤ 4096` token)

## 1. Yönerge Temizliği ve Uygunluk Filtresi Özeti

| Girdi | Giren İz | `question_cleaned` | Uygun İz | `manual_exclude` | `easy_true` | `consistency` | `no_boxed` | `question_has_boxed` | `domain` | `figure` | `missing_choices` | `incomplete_question` | `over_max_tokens` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft_all` | 67,626 | 0 | 60,814 | 0 | 2,948 | 1,158 | 0 | 39 | 15 | 1,485 | 490 | 677 | 0 |
| `sft_trans` | 11,902 | 8,053 | 8,858 | 6 | 0 | 1,482 | 0 | 94 | 0 | 77 | 787 | 598 | 0 |
| `sft_val` | 798 | 0 | 723 | 0 | 36 | 16 | 0 | 0 | 0 | 11 | 4 | 8 | 0 |

> [!NOTE]
> **`val-200` eksik tabakalar** (başka tabakadan doldurulmadı):
> - `(science, long, choice)`: hedef 3, bulunan 2

## 2. Küme Özeti ve Token Dağılımları

> **Not:** `S1K-mix` ile `S1K-mid` aynı örnek sayısındadır (`1.000`), ancak kısa/orta-uzun karışımı nedeniyle **toplam token sayıları farklıdır**.

| Küme | Kayıt | Toplam Token | `question_cleaned` | Soruda `\boxed` | `think_tokens` (p10 / med / p90) | `total_tokens` (p10 / med / p90) |
|---|---:|---:|---:|---:|---|---|
| `S2K-mid` | 2,000 | 4,795,936 | 0 | 0 | 910 / 1862 / 3180 | 1256 / 2325 / 3675 |
| `S1K-mid` | 1,000 | 2,396,616 | 0 | 0 | 900 / 1852 / 3212 | 1258 / 2314 / 3701 |
| `S1K-mix` | 1,000 | 1,581,266 | 0 | 0 | 317 / 732 / 2830 | 573 / 1002 / 3338 |
| `S1K-trans` | 1,000 | 2,702,955 | 606 | 0 | 1678 / 2034 / 3054 | 2091 / 2459 / 3665 |
| `S1K-match` | 1,000 | 2,702,967 | 0 | 0 | 1618 / 2070 / 3147 | 2091 / 2459 / 3665 |
| `val-200` | 199 | 485,276 | 0 | 0 | 844 / 1915 / 3337 | 1228 / 2335 / 3803 |
| `smoke-64` | 64 | 47,413 | 0 | 0 | 256 / 472 / 678 | 492 / 789 / 940 |

## 3. Küme Bazında Dağılımlar

### `S2K-mid` (2,000 kayıt)
- **Alan:** `math`: 1,200, `science`: 800
- **Kova:** `medium`: 1,140, `long`: 860
- **`answer_type`:** `float`: 828, `expr`: 706, `int`: 263, `choice`: 200, `frac`: 3
- **Zorluk:** `0.7`: 809, `0.8`: 443, `0.6`: 407, `0.9`: 341
- **Kaynak:** `barandinho_webinstruct`: 1,272, `barandinho_dapo_math`: 728

### `S1K-mid` (1,000 kayıt)
- **Alan:** `math`: 600, `science`: 400
- **Kova:** `medium`: 570, `long`: 430
- **`answer_type`:** `float`: 407, `expr`: 364, `int`: 126, `choice`: 100, `frac`: 3
- **Zorluk:** `0.7`: 403, `0.8`: 221, `0.6`: 205, `0.9`: 171
- **Kaynak:** `barandinho_webinstruct`: 632, `barandinho_dapo_math`: 368

### `S1K-mix` (1,000 kayıt)
- **Alan:** `math`: 600, `science`: 400
- **Kova:** `short`: 500, `medium`: 285, `long`: 215
- **`answer_type`:** `float`: 391, `expr`: 329, `int`: 174, `choice`: 100, `frac`: 6
- **Zorluk:** `0.6`: 343, `0.7`: 336, `0.8`: 199, `0.9`: 90, `0.4`: 32
- **Kaynak:** `barandinho_webinstruct`: 664, `barandinho_dapo_math`: 336

### `S1K-trans` (1,000 kayıt)
- **Alan:** `math`: 1,000
- **Kova:** `medium`: 570, `long`: 430
- **`answer_type`:** `int`: 525, `expr`: 304, `choice`: 100, `frac`: 51, `float`: 20
- **Zorluk:** `0.7`: 931, `0.6`: 68, `0.4`: 1
- **Kaynak:** `openthoughts_tr_18k`: 1,000

### `S1K-match` (1,000 kayıt)
- **Alan:** `math`: 1,000
- **Kova:** `medium`: 570, `long`: 430
- **`answer_type`:** `int`: 361, `expr`: 304, `float`: 235, `choice`: 100
- **Zorluk:** `0.9`: 360, `0.7`: 320, `0.8`: 298, `0.6`: 22
- **Kaynak:** `barandinho_dapo_math`: 602, `barandinho_webinstruct`: 398

### `val-200` (199 kayıt)
- **Alan:** `math`: 120, `science`: 79
- **Kova:** `medium`: 114, `long`: 85
- **`answer_type`:** `float`: 80, `expr`: 70, `int`: 29, `choice`: 19, `frac`: 1
- **Zorluk:** `0.7`: 85, `0.8`: 47, `0.6`: 36, `0.9`: 31
- **Kaynak:** `barandinho_webinstruct`: 129, `barandinho_dapo_math`: 70

### `smoke-64` (64 kayıt)
- **Alan:** `math`: 38, `science`: 26
- **Kova:** `short`: 64
- **`answer_type`:** `float`: 26, `expr`: 24, `int`: 11, `choice`: 3
- **Zorluk:** `0.6`: 31, `0.7`: 17, `0.8`: 11, `0.4`: 4, `0.9`: 1
- **Kaynak:** `barandinho_webinstruct`: 43, `barandinho_dapo_math`: 21

## 4. Kümeler Arası Soru (`question_id`) Örtüşme Matrisi

| Küme | `S2K-mid` | `S1K-mid` | `S1K-mix` | `S1K-trans` | `S1K-match` | `val-200` | `smoke-64` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S2K-mid` | 2,000 | 1,000 | 507 | 0 | 110 | 0 | 1 |
| `S1K-mid` | 1,000 | 1,000 | 500 | 0 | 50 | 0 | 0 |
| `S1K-mix` | 507 | 500 | 1,000 | 0 | 39 | 0 | 64 |
| `S1K-trans` | 0 | 0 | 0 | 1,000 | 0 | 0 | 0 |
| `S1K-match` | 110 | 50 | 39 | 0 | 1,000 | 0 | 0 |
| `val-200` | 0 | 0 | 0 | 0 | 0 | 199 | 0 |
| `smoke-64` | 1 | 0 | 64 | 0 | 0 | 0 | 64 |

## 5. `S1K-trans` ↔ `S1K-match` Eşleme Farkı

- **Çift sayısı:** `1,000`
- **Ortalama `|total_tokens farkı|`:** `0.22`
- **En büyük `|total_tokens farkı|`:** `7`
- **Kullanılan tolerans dağılımı:** `100`: 1,000
