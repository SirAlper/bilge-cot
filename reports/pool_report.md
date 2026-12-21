# Faz 3: Soru Havuzu ve Kirlenme Raporu (`reports/pool_report.md`)

- **Git hash:** `c9e3281-dirty` · **Seed:** `0` · **Tarih (UTC):** `2026-12-21 08:00:45 UTC`
- **Kapsam dışı / ertelenen kaynaklar (v1):** `AlicanKiraz0/Turkish-CoT-Instruct-Dataset` (lisans: `apache-2.0` — gold yok (tek model cevabı, MiniMax-M3); soru üretici model belirtilmemiş. MiniMax-M3 lisansı ve API şartları çıktıların eğitimde kullanılmasını yasaklamıyor.); `Ethosoft/OpenR1TurkishReasoning` (lisans: `apache-2.0` — A5 ablation'ı için ayrıldı, v1'de yok); `barandinho/turkish-math-rlvr` (lisans: `unknown` — lisansı belirsiz + gemma-3-4b-it pass_rate; RL/AMC ve MATH-500 çıkarımı bu sürümde dışarıda bırakıldı / ertelendi).

> [!WARNING]
> **YKS kontrolü bekliyor, Faz 9 öncesi yeniden çalıştır** (`data/eval/yks/` boş veya mevcut değil; YKS metinleri yalnızca yerelde taranır ve hiçbir yere yüklenmez.)

## 1. Kaynak × Filtre Sayım Tablosu (Ana Havuz — Soru Düzeyinde)

| Kaynak | Ham Satır | Gruplu Soru | `fixed_formfeed` | `removed_control_chars` | `trace_fixed_formfeed` | `trace_removed_control_chars` | `broken_markup` | Lisans | `id_match_rejected_trace_conflict` | `webinstruct_ref_trace_conflict` | Gold Çözülen | `unverifiable_gold` | Doğrulanabilir | `answer_leak` | Çoklu Alt Soru Sonrası | Tekilleştirme Sonrası | Kirlenme Sonrası |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `barandinho_dapo_math` | 48,559 | 13,148 | 599 | 20 | 2 | 0 | 2 | 13,146 | 420 | 0 | 13,118 | 1 | 13,117 | 0 | 12,985 | 12,844 | 12,724 |
| `barandinho_dapo_math_original` | 9,566 | 9,566 | 512 | 20 | 5 | 11 | 2 | 9,564 | 199 | 0 | 6,487 | 0 | 6,487 | 0 | 6,429 | 28 | 28 |
| `barandinho_webinstruct` | 72,793 | 39,808 | 0 | 93 | 0 | 110 | 67 | 39,741 | 5,560 | 5,560 | 34,006 | 120 | 33,886 | 14 | 31,353 | 30,720 | 30,719 |
| **Toplam** | **130,918** | **62,522** | **1,111** | **133** | **7** | **121** | **71** | **62,451** | **6,179** | **5,560** | **53,611** | **121** | **53,490** | **14** | **50,767** | **43,592** | **43,471** |

- **Ana havuz tekilleştirme:** `dropped_exact=6,596` (`dropped_exact_gold_mismatch=97`), `dropped_minhash=579` (`dropped_minhash_gold_mismatch=301`)

## 2. Gold Kaynağı Dağılımı (`gold_source` — Ana Havuz)

| `gold_source` | Soru Sayısı |
|---|---:|
| `webinstruct_verified` | 28,531 |
| `dapo_math_17k` | 11,376 |
| `consensus_boxed` | 3,089 |
| `single_verified_boxed` | 475 |

### Ham Referans–İz Uyum Denetimi (DAPO / WebInstruct Parquet Karşılaştırması)

| Kaynak | Referans | `direct_id` | `num_sig` | Referans Bulunamadı | Kesin Eşleşen | Toleransla Eşleşen | Çelişen | Çelişki Oranı |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `barandinho_dapo_math` | `dapo_math_17k` | 244 | 11,552 | 1,350 | 11,707 | 0 | 89 | 0.75% |
| `barandinho_dapo_math_original` | `dapo_math_17k` | 79 | 5,288 | 1,037 | 5,290 | 0 | 77 | 1.43% |
| `barandinho_webinstruct` | `webinstruct_verified` | 37,160 | 0 | 2,581 | 14,420 | 17,200 | 5,540 | 14.91% |

### Gold–İz Uyumsuzluk Denetimi (Doğrulanmış İzlerin Hiçbiri `gold` ile Uyuşmayanlar)

| Kaynak | `gold_source` | Denetlenen Soru | Uyumsuz | Uyumsuzluk Oranı |
|---|---|---:|---:|---:|
| `barandinho_dapo_math` | `consensus_boxed` | 1,324 | 0 | 0.00% |
| `barandinho_dapo_math` | `dapo_math_17k` | 11,354 | 0 | 0.00% |
| `barandinho_dapo_math` | `single_verified_boxed` | 46 | 0 | 0.00% |
| `barandinho_dapo_math_original` | `dapo_math_17k` | 22 | 0 | 0.00% |
| `barandinho_dapo_math_original` | `single_verified_boxed` | 6 | 0 | 0.00% |
| `barandinho_webinstruct` | `consensus_boxed` | 1,765 | 0 | 0.00% |
| `barandinho_webinstruct` | `single_verified_boxed` | 423 | 0 | 0.00% |
| `barandinho_webinstruct` | `webinstruct_verified` | 28,531 | 0 | 0.00% |

## 3. Alan, Kaynak × Alan Çapraz Tablosu ve Bölmeler (`cold` / `rl` / `val`)

### Kaynak × Alan Çapraz Tablosu

| Kaynak | `math` | `science` | `code` | `logic` | Toplam |
|---|---:|---:|---:|---:|---:|
| `barandinho_dapo_math` | 12,724 | 0 | 0 | 0 | **12,724** |
| `barandinho_dapo_math_original` | 28 | 0 | 0 | 0 | **28** |
| `barandinho_webinstruct` | 10,634 | 20,071 | 13 | 1 | **30,719** |
| **Toplam** | **23,386** | **20,071** | **13** | **1** | **43,471** |

- **`unmapped_category` sayacı:** `0`

### Bölmeler (`cold` / `rl` / `val`)

> **Not (`rl` bölmesi):** Faz 3'te `rl` ve `val` bölmeleri her `(domain, source)` katmanından orantılı ve rastgele (`seed` sabit) ayrılmıştır; böylece `cold` bölmesinin DAPO matematik kapsamı korunur. Gerçek zor/öğrenilebilir RL seçimi Faz 4 `pass_rate` sinyaliyle yapılacaktır.

| Bölme (`split`) | Soru Sayısı |
|---|---:|
| `cold` | 41,971 |
| `rl` | 1,000 |
| `val` | 500 |

### Kolay Soru (`easy=true`) Oranları (`domain` × `source`)

- **`easy_keep_fraction`:** `1.00` · **`easy_rel_tol`:** `0.0001` (`easy=true` kayıtlar havuzdan silinmedi, yalnızca yerelde yeniden hesaplanıp işaretlendi; `answer_type=choice` kayıtlarında `easy=None` / `choice_single_guess`.)

| Alan (`domain`) | Kaynak | Toplam | `choice`→`None` | `no_flag` | Değerlendirilen | `easy_raw` | `easy` (yeni) | Oran |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `code` | `barandinho_webinstruct` | 13 | 3 | 0 | 10 | 1 | 0 | 0.00% |
| `logic` | `barandinho_webinstruct` | 1 | 0 | 0 | 1 | 0 | 0 | 0.00% |
| `math` | `barandinho_dapo_math` | 12,724 | 0 | 0 | 12,724 | 793 | 793 | 6.23% |
| `math` | `barandinho_dapo_math_original` | 28 | 0 | 0 | 28 | 1 | 1 | 3.57% |
| `math` | `barandinho_webinstruct` | 10,634 | 3,408 | 2 | 7,224 | 1,383 | 159 | 2.20% |
| `science` | `barandinho_webinstruct` | 20,071 | 1,378 | 96 | 18,597 | 1,155 | 441 | 2.37% |
| **Toplam** | | **43,471** | **4,789** | **98** | **38,584** | **3,333** | **1,394** | **3.61%** |

## 4. Çeviri Ablation Havuzu (Ayrı Tutulur — `S1K-trans` / A5)

| Kaynak | Ham Satır | `fixed_formfeed` | `removed_control_chars` | `trace_fixed_formfeed` | `trace_removed_control_chars` | `broken_markup` | Gold Çözülen | `unverifiable_gold` | Doğrulanabilir | `answer_leak` | Tekilleştirme Sonrası | Kirlenme Sonrası |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `openthoughts_tr_18k` | 17,657 | 0 | 10 | 0 | 0 | 0 | 17,651 | 1,169 | 16,482 | 0 | 15,465 | 15,425 |

- **Çeviri havuzu tekilleştirme:** `dropped_exact=154` (`dropped_exact_gold_mismatch=139`), `dropped_minhash=75` (`dropped_minhash_gold_mismatch=42`)
- **Çeviri havuzu `gold_source`:** `self_answer_unverified`: `15,425` (izler doğrulanmamış / `verified=False`).
- **Çeviri havuzu kirlenme elenen:** `40` (13-gram: `8`, sayı imzası: `30`, anlamsal kosinüs: `2`, `manual_review`: `0`)

## 5. Kirlenme Kontrolü ve Taranan Eval Dosyaları (SHA-256)

- **Ana havuz elenen:** `121` (13-gram: `37`, sayı imzası: `64`, anlamsal kosinüs: `16`, `manual_review`: `4`)
- **YKS durumu:** ⏳ YKS kontrolü bekliyor, Faz 9 öncesi yeniden çalıştır

| Eval Dosyası (`data/eval/`) | SHA-256 |
|---|---|
| `gsm8k_tr.jsonl` | `d8472843a627dc5b1a47ab6687b0539d7f7c1fe9434399d93da2f294e9e78457` |
| `gsm8k_tr_sub200.jsonl` | `4b3ea0284ca2fed1c227e6339d8a80acd668d1d2312af4277b4b8a3af604a071` |
| `math500_tr.jsonl` | `8b1529d05960d32fa10e68e9aea72696c2cefb33917214971424fa87620bc19c` |
| `yerli_tr_mini.jsonl` | `02c1a0a74929ebab5dfdd1adc71fa5cd4452304da7bc079ecffff97d9bbbcb25` |
