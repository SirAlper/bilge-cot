# Faz 4: Cevap (Düşünce) Filtreleme Raporu (`reports/filter_report.md`)

- **Git hash:** `c6d062b-dirty` · **Seed:** `0` · **Profil:** `free` · **`webinstruct_rel_tol`:** `0.01`
- **`lang.py` metrik sürümü:** `v2_formula_filter` *(Not: Formül satırı eleme kuralı Faz 4'te eklendi; `reports/baseline.md` yeniden üretilmedi, oradaki TR oranı metrik sürümü v1 ile ölçülmüştür.)*

## Bölüm: `cold`

- **İz:** `106,996` → **`67,626`** (`%63.20`) · **Soru:** `41,971` → **`31,544`**
- **4096 token üstü oran:** `31,697` / `102,118` (`%31.04`)

### Filtre Bazında Elenen İzler

| Filtre | Elenen İz |
|---|---:|
| `format` | 13 |
| `foreign_script` | 4,865 |
| `length` | 31,697 |
| `short_think` | 4 |
| `repetition` | 54 |
| `wrong_answer` | 590 |
| `consistency` | 285 |
| `eval_ngram13` | 15 |
| `language` | 1,847 |

### Kaynak Bazında Kalan / Elenen

| Kaynak | Giren İz | Kalan İz | Oran | Giren Soru | Kalan Soru |
|---|---:|---:|---:|---:|---:|
| `barandinho_dapo_math` | 51,847 | 30,407 | 58.65% | 12,284 | 8,450 |
| `barandinho_dapo_math_original` | 27 | 5 | 18.52% | 27 | 5 |
| `barandinho_webinstruct` | 55,122 | 37,214 | 67.51% | 29,660 | 23,089 |

### Uzunluk Kovaları ve Tutarlılık Dağılımı

- **Uzunluk kovaları:** `{"long": 24523, "medium": 32513, "short": 10590}`
- **Tutarlılık (`consistency`):** `{"consistent": 66425, "unknown": 1201}`
- **Uzunluk histogramı (kalan):** `{"[0, 500)": 2012, "[500, 1000)": 8578, "[1000, 1500)": 10797, "[1500, 2000)": 11032, "[2000, 2500)": 10666, "[2500, 3000)": 9221, "[3000, 3500)": 7863, "[3500, 4096)": 7449, "[4096, 8192)": 8, "[8192, 16384)": 0}`
- **TR oranı histogramı (kalan):** `{"[0.95, 0.96)": 845, "[0.96, 0.97)": 1574, "[0.97, 0.98)": 2703, "[0.98, 0.99)": 5582, "[0.99, 1)": 56922}`

## Bölüm: `val`

- **İz:** `1,276` → **`798`** (`%62.54`) · **Soru:** `500` → **`377`**
- **4096 token üstü oran:** `380` / `1,214` (`%31.30`)

### Filtre Bazında Elenen İzler

| Filtre | Elenen İz |
|---|---:|
| `format` | 0 |
| `foreign_script` | 62 |
| `length` | 380 |
| `short_think` | 0 |
| `repetition` | 0 |
| `wrong_answer` | 8 |
| `consistency` | 7 |
| `eval_ngram13` | 0 |
| `language` | 21 |

### Kaynak Bazında Kalan / Elenen

| Kaynak | Giren İz | Kalan İz | Oran | Giren Soru | Kalan Soru |
|---|---:|---:|---:|---:|---:|
| `barandinho_dapo_math` | 626 | 378 | 60.38% | 147 | 108 |
| `barandinho_webinstruct` | 650 | 420 | 64.61% | 353 | 269 |

### Uzunluk Kovaları ve Tutarlılık Dağılımı

- **Uzunluk kovaları:** `{"long": 299, "medium": 390, "short": 109}`
- **Tutarlılık (`consistency`):** `{"consistent": 782, "unknown": 16}`
- **Uzunluk histogramı (kalan):** `{"[0, 500)": 17, "[500, 1000)": 92, "[1000, 1500)": 131, "[1500, 2000)": 119, "[2000, 2500)": 140, "[2500, 3000)": 113, "[3000, 3500)": 94, "[3500, 4096)": 92, "[4096, 8192)": 0, "[8192, 16384)": 0}`
- **TR oranı histogramı (kalan):** `{"[0.95, 0.96)": 10, "[0.96, 0.97)": 17, "[0.97, 0.98)": 32, "[0.98, 0.99)": 74, "[0.99, 1)": 665}`

## Bölüm: `trans`

- **İz:** `15,473` → **`11,902`** (`%76.92`) · **Soru:** `15,425` → **`11,871`**
- **4096 token üstü oran:** `3,239` / `15,451` (`%20.96`)

### Filtre Bazında Elenen İzler

| Filtre | Elenen İz |
|---|---:|
| `format` | 0 |
| `foreign_script` | 22 |
| `length` | 3,239 |
| `short_think` | 6 |
| `repetition` | 60 |
| `wrong_answer` | 6 |
| `consistency` | 113 |
| `eval_ngram13` | 7 |
| `language` | 118 |

### Kaynak Bazında Kalan / Elenen

| Kaynak | Giren İz | Kalan İz | Oran | Giren Soru | Kalan Soru |
|---|---:|---:|---:|---:|---:|
| `openthoughts_tr_18k` | 15,473 | 11,902 | 76.92% | 15,425 | 11,871 |

### Uzunluk Kovaları ve Tutarlılık Dağılımı

- **Uzunluk kovaları:** `{"long": 10572, "medium": 1329, "short": 1}`
- **Tutarlılık (`consistency`):** `{"consistent": 10420, "unknown": 1482}`
- **Uzunluk histogramı (kalan):** `{"[0, 500)": 0, "[500, 1000)": 1, "[1000, 1500)": 3, "[1500, 2000)": 157, "[2000, 2500)": 1165, "[2500, 3000)": 2998, "[3000, 3500)": 3915, "[3500, 4096)": 3652, "[4096, 8192)": 11, "[8192, 16384)": 0}`
- **TR oranı histogramı (kalan):** `{"[0.95, 0.96)": 57, "[0.96, 0.97)": 90, "[0.97, 0.98)": 178, "[0.98, 0.99)": 526, "[0.99, 1)": 11051}`
