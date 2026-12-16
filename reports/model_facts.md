# Model Ön Kontrol Raporu (`reports/model_facts.md`)

## 1. Ortam Bilgisi

| Alan | Değer |
|---|---|
| `python` | `3.12.15` |
| `git_hash` | `no-commit` |
| `timestamp_utc` | `2026-12-16 15:10:23 UTC` |
| `transformers` | `5.27.1` |
| `mlx` | `installed` |
| `mlx_lm` | `0.32.2` |
| `huggingface_hub` | `2.7.0` |
| `datasets` | `5.2.0` |
| `torch` | `2.15.0` |

## 2. Temel Model: `BILGEM-AI/Bilge-9B-base`

### 2.1 `config.json`

| Parametre | Değer | Durum / Not |
|---|---|---|
| `model_type` | `qwen3` | Mimari: `['Qwen3ForCausalLM']` |
| `vocab_size` | `144000` | ✅ 144.000 eşleşiyor |
| `tie_word_embeddings` | `False` | Faz 2 ve Faz 6 (`lm_head` eğitimi) için kritik |
| `max_position_embeddings` | `40960` | Bağlam uzunluğu |
| `rope_theta` | `1000000.0` | ✅ 1e6 doğrulandı |
| `hidden_size` / `num_hidden_layers` | `4096` / `36` | heads: `32` / kv: `8` |

### 2.2 `tokenizer_config.json` & `tokenizer.json`

- `chat_template` var mı?: **Hayır**
- `bos_token`: `<|im_start|>` · `eos_token`: `<|im_end|>` · `pad_token`: `<|pad|>`
- Toplam `added_tokens`: `256` (reserved sayısı: `248`, `<think>` özel token var mı: `False`)

| Token ID | Beklenen | Gerçek | Eşleşme |
|---|---|---|---|
| `0` | `<|im_start|>` | `<|im_start|>` | ✅ |
| `1` | `<|im_end|>` | `<|im_end|>` | ✅ |
| `2` | `<|pad|>` | `<|pad|>` | ✅ |
| `6` | `<tool_call>` | `<tool_call>` | ✅ |
| `8` | `<|bilge_reserved_special_token_2|>` | `<|bilge_reserved_special_token_2|>` | ✅ |
| `9` | `<|bilge_reserved_special_token_3|>` | `<|bilge_reserved_special_token_3|>` | ✅ |

### 2.3 `generation_config.json`

- Dosya mevcut mu?: `Evet`
- `repetition_penalty`: `1.1` ⚠️ **1.0 değil! Projede her yerde `repetition_penalty=1.0` zorlanmalı.**
- `do_sample`: `True` · `temperature`: `0.6` · `top_p`: `0.9`
- `bos_token_id`: `0` · `eos_token_id`: `[1]` · `pad_token_id`: `2`

## 2B. Yerel MLX Modeli: `mesutfelat/mesutfelat-Bilge-9B-base-MLX-4bit-head-8bit (`models/bilge-9b-4bit-head8`)`

### 2B.1 `config.json`

| Parametre | Değer | Durum / Not |
|---|---|---|
| `model_type` | `qwen3` | Mimari: `['Qwen3ForCausalLM']` |
| `vocab_size` | `144000` | ✅ 144.000 eşleşiyor |
| `tie_word_embeddings` | `False` | Faz 2 ve Faz 6 (`lm_head` eğitimi) için kritik |
| `max_position_embeddings` | `40960` | Bağlam uzunluğu |
| `rope_theta` | `1000000.0` | ✅ 1e6 doğrulandı |
| `hidden_size` / `num_hidden_layers` | `4096` / `36` | heads: `32` / kv: `8` |
| `quantization` | `{'group_size': 64, 'bits': 4, 'mode': 'affine', 'lm_head': {'bits': 8, 'group_size': 64, 'mode': 'affine'}}` | MLX nicemleme yapılandırması |

### 2B.2 `tokenizer_config.json` & `tokenizer.json`

- `chat_template` var mı?: **Hayır**
- `bos_token`: `<|im_start|>` · `eos_token`: `<|im_end|>` · `pad_token`: `<|pad|>`
- Toplam `added_tokens`: `256` (reserved sayısı: `248`, `<think>` özel token var mı: `False`)

| Token ID | Beklenen | Gerçek | Eşleşme |
|---|---|---|---|
| `0` | `<|im_start|>` | `<|im_start|>` | ✅ |
| `1` | `<|im_end|>` | `<|im_end|>` | ✅ |
| `2` | `<|pad|>` | `<|pad|>` | ✅ |
| `6` | `<tool_call>` | `<tool_call>` | ✅ |
| `8` | `<|bilge_reserved_special_token_2|>` | `<|bilge_reserved_special_token_2|>` | ✅ |
| `9` | `<|bilge_reserved_special_token_3|>` | `<|bilge_reserved_special_token_3|>` | ✅ |

### 2B.3 `generation_config.json`

- Dosya mevcut mu?: `Evet`
- `repetition_penalty`: `1.1` ⚠️ **1.0 değil! Projede her yerde `repetition_penalty=1.0` zorlanmalı.**
- `do_sample`: `True` · `temperature`: `0.6` · `top_p`: `0.9`
- `bos_token_id`: `0` · `eos_token_id`: `[1]` · `pad_token_id`: `2`

## 3. Referans Akıl Yürütme Modeli: `AlperKTS/KTS-Bilge-9B-Reasoning`

- `chat_template` var mı?: **Evet**
- Şablonda `think` geçiyor mu?: `True`
- `<think>` / `</think>` özel token mı?: `False` (`{}`)
- Kodlama biçimi: **`plain_text_tag`**
- `tie_word_embeddings`: `False` · `vocab_size`: `144000` · `rope_theta`: `1000000.0`
- `generation_config.repetition_penalty`: `1.0`

```jinja2
{%- set eff = 'off' if (enable_thinking is defined and not enable_thinking) else (reasoning_effort if (reasoning_effort is defined and reasoning_effort in ['off', 'low', 'medium', 'high']) else ('medium' if (enable_thinking is defined and enable_thinking) else 'off')) -%}
{%- set eff_line = '#reasoning_effort=' + eff if eff in ['low', 'medium', 'high'] else '' -%}
{%- set has_sys = messages and messages[0]['role'] == 'system' -%}
{%- set has_tools = tools is defined and tools -%}
{%- if has_sys or has_tools or eff_line -%}
  {{- '<|im_start|>system\n' -}}
  {%- set sys_ns = namespace(has_body=false) -%}
  {%- if has_sys and messages[0]['content'] -%}
    {{- messages[0]['content'] -}}
    {%- set sys_ns.has_body = true -%}
  {%- endif -%}
  {%- if has_tools -%}
    {%- if sys_ns.has_body -%}{{- '\n\n' -}}{%- endif -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
    {%- for tool in tools -%}
      {{- tool | tojson -}}
      {%- if not loop.last -%}{{- '\n' -}}{%- endif -%}
    {%- endfor -%}
    {{- '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>' -}}
    {%- set sys_ns.has_body = true -%}
  {%- endif -%}
  {%- if eff_line and (not has_sys or '#reasoning_effort=' not in (messages[0]['content'] or '')) -%}
    {%- if sys_ns.has_body -%}{{- '\n' -}}{%- endif -%}
    {{- eff_line -}}
  {%- endif -%}
  {{- '<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
  {%- if not (loop.first and message['role'] == 'system') -%}
    {%- if message['role'] == 'tool' -%}
      {%- if loop.index0 == 0 or messages[loop.index0 - 1]['role'] != 'tool' -%}
        {{- '<|im_start|>user\n' -}}
      {%- endif -%}
      {{- '<tool_response>\n' + (message['content'] or '') + '\n</tool_response>' -}}
      {%- if loop.last or messages[loop.index0 + 1]['role'] != 'tool' -%}
        {{- '<|im_end|>\n' -}}
      {%- else -%}
        {{- '\n' -}}
      {%- endif -%}
    {%- elif message['role'] == 'assistant' -%}
      {{- '<|im_start|>assistant\n' -}}
        {%- set asst_ns = namespace(has_text=false) -%}
        {%- if message.reasoning_content is defined and message.reasoning_content -%}
          {{- '<think>\n' + message.reasoning_content + '\n</think>\n' + (message.content or '') -}}
          {%- set asst_ns.has_text = true -%}
        {%- elif message.content -%}
          {{- message.content -}}
          {%- set asst_ns.has_text = true -%}
        {%- endif -%}
        {%- if message.tool_calls is defined and message.tool_calls -%}
          {%- for tool_call in message.tool_calls -%}
            {%- if asst_ns.has_text and not (loop.first and message.reasoning_content is defined and message.reasoning_content and not message.content) -%}
              {{- '\n' -}}
            {%- endif -%}
            {%- set fn = tool_call.function if tool_call.function is defined else tool_call -%}
            {{- '<tool_call>\n{"name": ' + (fn.name | tojson) + ', "arguments": ' -}}
            {%- if fn.arguments is string -%}
              {{- fn.arguments -}}
            {%- else -%}
              {{- fn.arguments | tojson -}}
            {%- endif -%}
            {{- '}\n</tool_call>' -}}
            {%- set asst_ns.has_text = true -%}
          {%- endfor -%}
        {%- endif -%}
        {{- '<|im_end|>\n' -}}
    {%- else -%}
      {{- '<|im_start|>' + message['role'] + '\n' + (message['content'] or '') + '<|im_end|>\n' -}}
    {%- endif -%}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {%- if eff == 'off' -%}
    {{- '<|im_start|>assistant\n<think>\n\n</think>\n' -}}
  {%- else -%}
    {{- '<|im_start|>assistant\n<think>\n' -}}
  {%- endif -%}
{%- endif -%}
```

## 4. Topluluk MLX Adayları (İndirme Öncesi Boyut Özeti)

| Repo | Tahmini Boyut | İndirme | Beğeni | Quantization Notu |
|---|---|---|---|---|
| `OrkhonAI/Orkhon-Bilge-9B-base-MLX-4bit` | 4.74 GB | 336 | 1 | bits=4, group_size=64 |
| `risorc/risorc-Bilge-9B-MLX-mixed-4-6` | 5.14 GB | 222 | 0 | bits=4, group_size=64, lm_head=6-bit |
| `risorc/risorc-Bilge-9B-MLX-3bit` | 3.69 GB | 218 | 0 | bits=3, group_size=64 |
| `risorc/risorc-Bilge-9B-MLX-6bit` | 6.84 GB | 216 | 0 | bits=6, group_size=64 |
| `risorc/risorc-Bilge-9B-MLX-5bit` | 5.79 GB | 203 | 0 | bits=5, group_size=64 |
| `risorc/risorc-Bilge-9B-MLX-4bit` | 4.74 GB | 153 | 0 | bits=4, group_size=64 |
| `mesutfelat/mesutfelat-Bilge-9B-base-MLX-bf16` | 16.83 GB | 153 | 0 | — |
| `risorc/risorc-Bilge-9B-MLX-8bit` | 8.95 GB | 148 | 0 | bits=8, group_size=64 |
| `AlperKTS/KTS-Bilge-9B-Reasoning-MLX-8bit` | 8.95 GB | 116 | 2 | bits=8, group_size=64 |
| `AlperKTS/KTS-Bilge-9B-Reasoning-MLX-4bit` | 5.02 GB | 103 | 2 | bits=4, group_size=64, lm_head=8-bit |
| `mesutfelat/mesutfelat-Bilge-9B-base-MLX-6bit` | 6.84 GB | 91 | 0 | bits=6, group_size=64 |
| `mesutfelat/mesutfelat-Bilge-9B-base-MLX-5bit` | 5.79 GB | 90 | 0 | bits=5, group_size=64 |
| `brscnasln/Bilge-9B-base-MLX` | 4.74 GB | 83 | 0 | bits=4, group_size=64, lm_head=4-bit |
| `mesutfelat/mesutfelat-Bilge-9B-base-MLX-4bit-head-bf16` | 5.53 GB | 47 | 0 | bits=4, group_size=64 |
| `mesutfelat/mesutfelat-Bilge-9B-base-MLX-8bit` | 8.95 GB | 44 | 0 | bits=8, group_size=64 |
| `mesutfelat/mesutfelat-Bilge-9B-base-MLX-4bit-head-8bit` | 5.02 GB | 41 | 0 | bits=4, group_size=64, lm_head=8-bit |
| `mesutfelat/mesutfelat-Bilge-9B-base-MLX-4bit` | 4.74 GB | 39 | 0 | bits=4, group_size=64 |
| `mesutfelat/mesutfelat-Bilge-9B-base-MLX-4bit-mixed` | 6.32 GB | 36 | 0 | bits=4, group_size=64 |

## 5. Mac MLX Hız ve Tamamlama Testi

- Model: `mesutfelat/mesutfelat-Bilge-9B-base-MLX-4bit-head-8bit`
- Prompt: `Türkiye'nin başkenti`
- Prompt tok/s: `2.561` · Generation tok/s: `17.171`
- Peak memory: `5.42` GB
- Çıktı: `Ankara'da, 1,5 milyon metrekarelik bir alana yayılan, 1,2 milyon metrekarelik kapalı alanı ve 1,2 milyon metrekarelik açık alanı bulunan, 1,1 milyon metrekarelik inşaat alanı ve 1,1 milyon metrekarelik inşaat alanı bulunan, 1,1 milyon metrekarelik inşaat alanı ve 1,1`
