# Faz 3: Soru Havuzu ve Kirlenme Raporu (`reports/pool_report.md`)

- **Git hash:** `8ecdf2d-dirty` · **Seed:** `0` · **Tarih (UTC):** `2026-12-18 11:14:52 UTC`
- **Kapsam dışı / ertelenen kaynaklar (v1):** `AlicanKiraz0/Turkish-CoT-Instruct-Dataset` (lisans: `apache-2.0` — gold yok (tek model cevabı, MiniMax-M3); soru üretici model belirtilmemiş. MiniMax-M3 lisansı ve API şartları çıktıların eğitimde kullanılmasını yasaklamıyor.); `Ethosoft/OpenR1TurkishReasoning` (lisans: `apache-2.0` — A5 ablation'ı için ayrıldı, v1'de yok); `barandinho/turkish-math-rlvr` (lisans: `unknown` — lisansı belirsiz + gemma-3-4b-it pass_rate; RL/AMC ve MATH-500 çıkarımı bu sürümde dışarıda bırakıldı / ertelendi).

> [!WARNING]
> **YKS kontrolü bekliyor, Faz 9 öncesi yeniden çalıştır** (`data/eval/yks/` boş veya mevcut değil; YKS metinleri yalnızca yerelde taranır ve hiçbir yere yüklenmez.)

## 1. Kaynak × Filtre Sayım Tablosu (Ana Havuz — Soru Düzeyinde)

| Kaynak | Ham Satır | Gruplu Soru | `broken_markup` | Lisans | `id_match_rejected_trace_conflict` | `webinstruct_ref_trace_conflict` | Gold Çözülen | `unverifiable_gold` | Doğrulanabilir | `answer_leak` | Çoklu Alt Soru Sonrası | Tekilleştirme Sonrası | Kirlenme Sonrası |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `barandinho_dapo_math` | 48,559 | 13,148 | 2 | 13,146 | 420 | 0 | 13,119 | 1 | 13,118 | 0 | 12,986 | 12,845 | 12,746 |
| `barandinho_dapo_math_original` | 9,566 | 9,566 | 2 | 9,564 | 199 | 0 | 6,487 | 0 | 6,487 | 0 | 6,429 | 28 | 28 |
| `barandinho_webinstruct` | 72,793 | 39,808 | 67 | 39,741 | 6,926 | 6,926 | 32,582 | 397 | 32,185 | 14 | 29,665 | 29,088 | 29,087 |
| **Toplam** | **130,918** | **62,522** | **71** | **62,451** | **7,545** | **6,926** | **52,188** | **398** | **51,790** | **14** | **49,080** | **41,961** | **41,861** |

- **Ana havuz tekilleştirme:** `dropped_exact=6,581` (`dropped_exact_gold_mismatch=93`), `dropped_minhash=538` (`dropped_minhash_gold_mismatch=273`)

## 2. Gold Kaynağı Dağılımı (`gold_source` — Ana Havuz)

| `gold_source` | Soru Sayısı |
|---|---:|
| `webinstruct_verified` | 26,956 |
| `dapo_math_17k` | 11,393 |
| `consensus_boxed` | 3,037 |
| `single_verified_boxed` | 475 |

### Ham Referans–İz Uyum Denetimi (DAPO / WebInstruct Parquet Karşılaştırması)

| Kaynak | Referans | `direct_id` | `num_sig` | Referans Bulunamadı | Kesin Eşleşen | Toleransla Eşleşen | Çelişen | Çelişki Oranı |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `barandinho_dapo_math` | `dapo_math_17k` | 244 | 11,553 | 1,349 | 11,708 | 0 | 89 | 0.75% |
| `barandinho_dapo_math_original` | `dapo_math_17k` | 79 | 5,288 | 1,037 | 5,290 | 0 | 77 | 1.43% |
| `barandinho_webinstruct` | `webinstruct_verified` | 37,161 | 0 | 2,580 | 14,804 | 15,461 | 6,896 | 18.56% |

### Gold–İz Uyumsuzluk Denetimi (Doğrulanmış İzlerin Hiçbiri `gold` ile Uyuşmayanlar)

| Kaynak | `gold_source` | Denetlenen Soru | Uyumsuz | Uyumsuzluk Oranı |
|---|---|---:|---:|---:|
| `barandinho_dapo_math` | `consensus_boxed` | 1,329 | 0 | 0.00% |
| `barandinho_dapo_math` | `dapo_math_17k` | 11,371 | 0 | 0.00% |
| `barandinho_dapo_math` | `single_verified_boxed` | 46 | 0 | 0.00% |
| `barandinho_dapo_math_original` | `dapo_math_17k` | 22 | 0 | 0.00% |
| `barandinho_dapo_math_original` | `single_verified_boxed` | 6 | 0 | 0.00% |
| `barandinho_webinstruct` | `consensus_boxed` | 1,708 | 0 | 0.00% |
| `barandinho_webinstruct` | `single_verified_boxed` | 423 | 0 | 0.00% |
| `barandinho_webinstruct` | `webinstruct_verified` | 26,956 | 0 | 0.00% |

## 3. Alan, Kaynak × Alan Çapraz Tablosu ve Bölmeler (`cold` / `rl` / `val`)

### Kaynak × Alan Çapraz Tablosu

| Kaynak | `math` | `science` | `code` | `logic` | Toplam |
|---|---:|---:|---:|---:|---:|
| `barandinho_dapo_math` | 12,746 | 0 | 0 | 0 | **12,746** |
| `barandinho_dapo_math_original` | 28 | 0 | 0 | 0 | **28** |
| `barandinho_webinstruct` | 10,567 | 18,506 | 13 | 1 | **29,087** |
| **Toplam** | **23,341** | **18,506** | **13** | **1** | **41,861** |

- **`unmapped_category` sayacı:** `0`

### Bölmeler (`cold` / `rl` / `val`)

> **Not (`rl` bölmesi):** Faz 3'te `rl` ve `val` bölmeleri her `(domain, source)` katmanından orantılı ve rastgele (`seed` sabit) ayrılmıştır; böylece `cold` bölmesinin DAPO matematik kapsamı korunur. Gerçek zor/öğrenilebilir RL seçimi Faz 4 `pass_rate` sinyaliyle yapılacaktır.

| Bölme (`split`) | Soru Sayısı |
|---|---:|
| `cold` | 40,361 |
| `rl` | 1,000 |
| `val` | 500 |

## 4. Çeviri Ablation Havuzu (Ayrı Tutulur — `S1K-trans` / A5)

| Kaynak | Ham Satır | `broken_markup` | Gold Çözülen | `unverifiable_gold` | Doğrulanabilir | `answer_leak` | Tekilleştirme Sonrası | Kirlenme Sonrası |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `openthoughts_tr_18k` | 17,657 | 0 | 17,651 | 1,169 | 16,482 | 0 | 15,465 | 15,427 |

- **Çeviri havuzu tekilleştirme:** `dropped_exact=154` (`dropped_exact_gold_mismatch=139`), `dropped_minhash=75` (`dropped_minhash_gold_mismatch=42`)
- **Çeviri havuzu `gold_source`:** `self_answer_unverified`: `15,427` (izler doğrulanmamış / `verified=False`).
- **Çeviri havuzu kirlenme elenen:** `38` (13-gram: `8`, sayı imzası: `30`, anlamsal kosinüs: `0`)

## 5. Kirlenme Kontrolü ve Taranan Eval Dosyaları (SHA-256)

- **Ana havuz elenen:** `100` (13-gram: `37`, sayı imzası: `63`, anlamsal kosinüs: `0`)
- **YKS durumu:** ⏳ YKS kontrolü bekliyor, Faz 9 öncesi yeniden çalıştır

| Eval Dosyası (`data/eval/`) | SHA-256 |
|---|---|
| `gsm8k_tr.jsonl` | `d8472843a627dc5b1a47ab6687b0539d7f7c1fe9434399d93da2f294e9e78457` |
| `gsm8k_tr_sub200.jsonl` | `4b3ea0284ca2fed1c227e6339d8a80acd668d1d2312af4277b4b8a3af604a071` |
| `math500_tr.jsonl` | `8b1529d05960d32fa10e68e9aea72696c2cefb33917214971424fa87620bc19c` |
| `yerli_tr_mini.jsonl` | `02c1a0a74929ebab5dfdd1adc71fa5cd4452304da7bc079ecffff97d9bbbcb25` |
