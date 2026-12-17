# Token Satır Normu Kontrolü (`reports/token_rows.md`)

> Bu ölçümdeki L2 normları doğrudan BF16 ağırlıklardan değil, `models/bilge-9b-4bit-head8` safetensors dilimlerinden okunan **4-bit (`embed_tokens`) ve 8-bit (`lm_head`) MLX affine nicemlenmiş tensörlerin dequantize değerlerinden** hesaplanmıştır (tam model belleğe yüklenmemiştir).

- **Model dizini:** `models/bilge-9b-4bit-head8` · **vocab_size:** `144000` · **`tie_word_embeddings`:** `False`
- **Normal token örneklemi:** `n=1000` (id `≥ 256`, `seed=0`, aykırı eşiği `|z| ≥ 2.5`)
- **Git hash:** `e142bbd` · **Tarih (UTC):** `2026-12-17 17:17:47 UTC`

## 1. `model.embed_tokens` (4-bit dequantize (group_size=64))

- Normal 1000 token L2 normu: ort. **1.8196** ± **0.2554** · p5=1.3864 · medyan=1.8456 · p95=2.1774 (min=0.2520, max=2.3287)

| Token ID | Token | L2 Norm | Medyana Oran | z-skoru | Aykırı mı? |
|---:|---|---:|---:|---:|---|
| `0` | `<|im_start|>` | `1.7153` | `0.929×` | `-0.41` | ✅ Hayır |
| `1` | `<|im_end|>` | `1.0186` | `0.552×` | `-3.14` | ⚠️ Evet |
| `8` | `<|bilge_reserved_special_token_2|>` (tam yol `<think>`) | `0.2484` | `0.135×` | `-6.15` | ⚠️ Evet |
| `9` | `<|bilge_reserved_special_token_3|>` (tam yol `</think>`) | `0.2492` | `0.135×` | `-6.15` | ⚠️ Evet |

## 2. `lm_head` (8-bit dequantize (group_size=64))

- Normal 1000 token L2 normu: ort. **4.5869** ± **0.9066** · p5=3.2794 · medyan=4.4973 · p95=6.1762 (min=2.4482, max=7.7071)

| Token ID | Token | L2 Norm | Medyana Oran | z-skoru | Aykırı mı? |
|---:|---|---:|---:|---:|---|
| `0` | `<|im_start|>` | `3.0732` | `0.683×` | `-1.67` | ✅ Hayır |
| `1` | `<|im_end|>` | `4.5491` | `1.012×` | `-0.04` | ✅ Hayır |
| `8` | `<|bilge_reserved_special_token_2|>` (tam yol `<think>`) | `2.4483` | `0.544×` | `-2.36` | ✅ Hayır |
| `9` | `<|bilge_reserved_special_token_3|>` (tam yol `</think>`) | `2.4466` | `0.544×` | `-2.36` | ✅ Hayır |

## 3. Faz 6 Eğitim Önerisi (`trainable_token_indices` ve `lm_head`)

- **Ücretsiz yol (`think_mode: plain_text`):** Özel sohbet token'ları `[1]` aykırı norm gösterdiği için Faz 6.2'de `trainable_token_indices=[1]` ile eğitilmesi önerilir.
- **Tam yol (`think_mode: special_token`):** `[0, 1, 8, 9]` satırlarının tamamı eğitilmelidir.
- **`tie_word_embeddings = False`:** `embed_tokens` ve `lm_head` ağırlıkları ayrıdır. PEFT'te `trainable_token_indices` desteği yalnız `embed_tokens` içinse `lm_head` tarafında ilgili satırların da güncellenip güncellenmediği (gerekirse `modules_to_save=["lm_head"]` veya seçili satır gradyan hook'u) Faz 6.2 öncesi doğrulanmalıdır.
