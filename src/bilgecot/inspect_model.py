"""Model metadata inspection utilities for Faz 0 (Bilge-9B-base & reference models)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def load_inspect_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration for model inspection."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}")
    return data


def _extract_rope_theta(config: dict[str, Any]) -> float | None:
    if "rope_theta" in config and config["rope_theta"] is not None:
        return float(config["rope_theta"])
    rope_params = config.get("rope_parameters")
    if isinstance(rope_params, dict) and rope_params.get("rope_theta") is not None:
        return float(rope_params["rope_theta"])
    rope_scaling = config.get("rope_scaling")
    if isinstance(rope_scaling, dict) and rope_scaling.get("rope_theta") is not None:
        return float(rope_scaling["rope_theta"])
    return None


def analyze_config(
    config: dict[str, Any],
    *,
    expected_vocab_size: int,
    expected_rope_theta: float,
) -> dict[str, Any]:
    """Extract key architectural facts from config.json."""
    rope_theta = _extract_rope_theta(config)
    vocab_size = config.get("vocab_size")
    tie_word_embeddings = config.get("tie_word_embeddings")
    return {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures", []),
        "vocab_size": vocab_size,
        "vocab_size_matches": vocab_size == expected_vocab_size,
        "tie_word_embeddings": tie_word_embeddings,
        "max_position_embeddings": config.get("max_position_embeddings"),
        "rope_theta": rope_theta,
        "rope_theta_matches": (
            rope_theta is not None and abs(rope_theta - expected_rope_theta) < 1e-3
        ),
        "hidden_size": config.get("hidden_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "num_attention_heads": config.get("num_attention_heads"),
        "num_key_value_heads": config.get("num_key_value_heads"),
        "quantization": config.get("quantization"),
        "quantization_config": config.get("quantization_config"),
    }


def analyze_generation_config(
    gen_config: dict[str, Any] | None,
    *,
    required_repetition_penalty: float = 1.0,
) -> dict[str, Any]:
    """Inspect generation_config.json, especially repetition_penalty."""
    if not gen_config:
        return {
            "present": False,
            "repetition_penalty": None,
            "needs_rp_override": False,
            "raw": {},
        }
    rp = gen_config.get("repetition_penalty")
    needs_override = rp is not None and abs(float(rp) - required_repetition_penalty) > 1e-6
    return {
        "present": True,
        "repetition_penalty": rp,
        "needs_rp_override": needs_override,
        "do_sample": gen_config.get("do_sample"),
        "temperature": gen_config.get("temperature"),
        "top_p": gen_config.get("top_p"),
        "top_k": gen_config.get("top_k"),
        "bos_token_id": gen_config.get("bos_token_id"),
        "eos_token_id": gen_config.get("eos_token_id"),
        "pad_token_id": gen_config.get("pad_token_id"),
        "raw": gen_config,
    }


def _collect_added_tokens(
    tokenizer_config: dict[str, Any] | None,
    tokenizer_json: dict[str, Any] | None,
) -> dict[int, str]:
    id_to_content: dict[int, str] = {}
    if tokenizer_config:
        decoder = tokenizer_config.get("added_tokens_decoder") or {}
        if isinstance(decoder, dict):
            for k, v in decoder.items():
                try:
                    tid = int(k)
                except (TypeError, ValueError):
                    continue
                if isinstance(v, dict) and "content" in v:
                    id_to_content[tid] = str(v["content"])
    if tokenizer_json:
        added = tokenizer_json.get("added_tokens") or []
        if isinstance(added, list):
            for entry in added:
                if isinstance(entry, dict) and "id" in entry and "content" in entry:
                    id_to_content[int(entry["id"])] = str(entry["content"])
    return id_to_content


def _token_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict) and "content" in value:
        return str(value["content"])
    return str(value)


def analyze_tokenizer_files(
    tokenizer_config: dict[str, Any] | None,
    tokenizer_json: dict[str, Any] | None,
    *,
    expected_special_tokens: dict[int, str],
) -> dict[str, Any]:
    """Verify BOS/EOS/PAD, chat_template presence, and special token IDs."""
    tok_cfg = tokenizer_config or {}
    id_to_content = _collect_added_tokens(tokenizer_config, tokenizer_json)

    token_checks: dict[int, dict[str, Any]] = {}
    all_match = True
    for raw_id, expected_content in expected_special_tokens.items():
        tid = int(raw_id)
        actual = id_to_content.get(tid)
        matches = actual == expected_content
        if not matches:
            all_match = False
        token_checks[tid] = {
            "expected": expected_content,
            "actual": actual,
            "matches": matches,
        }

    all_contents = set(id_to_content.values())
    reserved_count = sum(1 for c in all_contents if "reserved_special_token" in c)
    think_tokens = {
        tid: content
        for tid, content in id_to_content.items()
        if content in {"<think>", "</think>"}
    }

    vocab_len: int | None = None
    if tokenizer_json and isinstance(tokenizer_json.get("model"), dict):
        vocab = tokenizer_json["model"].get("vocab")
        if isinstance(vocab, dict):
            vocab_len = len(vocab)

    chat_template = tok_cfg.get("chat_template")
    return {
        "has_chat_template": bool(chat_template),
        "chat_template": chat_template,
        "bos_token": _token_str(tok_cfg.get("bos_token")),
        "eos_token": _token_str(tok_cfg.get("eos_token")),
        "pad_token": _token_str(tok_cfg.get("pad_token")),
        "unk_token": _token_str(tok_cfg.get("unk_token")),
        "added_token_count": len(id_to_content),
        "reserved_token_count": reserved_count,
        "model_vocab_len": vocab_len,
        "has_think_special_token": bool(think_tokens),
        "think_special_tokens": think_tokens,
        "token_checks": token_checks,
        "all_expected_tokens_match": all_match,
    }


def analyze_reasoning_template(
    tokenizer_config: dict[str, Any] | None,
    tokenizer_json: dict[str, Any] | None,
) -> dict[str, Any]:
    """Analyze how a reference reasoning model encodes <think> blocks."""
    tok_cfg = tokenizer_config or {}
    chat_template = tok_cfg.get("chat_template")
    id_to_content = _collect_added_tokens(tokenizer_config, tokenizer_json)
    think_ids = {
        tid: content
        for tid, content in id_to_content.items()
        if "think" in content.lower()
    }
    think_is_special = any(c in {"<think>", "</think>"} for c in think_ids.values())
    template_str = chat_template if isinstance(chat_template, str) else ""
    mentions_think = "<think>" in template_str or "think" in template_str.lower()

    if think_is_special:
        encoding_style = "special_token"
    elif mentions_think:
        encoding_style = "plain_text_tag"
    elif chat_template:
        encoding_style = "chat_template_without_explicit_think"
    else:
        encoding_style = "no_chat_template"

    return {
        "has_chat_template": bool(chat_template),
        "chat_template": chat_template,
        "template_mentions_think": mentions_think,
        "think_is_special_token": think_is_special,
        "think_related_added_tokens": think_ids,
        "encoding_style": encoding_style,
    }


def format_bytes_gb(num_bytes: int | None) -> str:
    """Format a byte count in GiB (labeled GB for readability)."""
    if num_bytes is None:
        return "bilinmiyor"
    return f"{num_bytes / (1024**3):.2f} GB"


def _get_git_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "no-commit"
    except Exception:
        return "no-commit"


def collect_env_info() -> dict[str, str]:
    """Collect installed library versions relevant to Faz 0."""
    info: dict[str, str] = {
        "python": sys.version.split()[0],
        "git_hash": _get_git_hash(),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    for pkg in ("transformers", "mlx", "mlx_lm", "huggingface_hub", "datasets", "torch"):
        try:
            mod = __import__(pkg)
            info[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            info[pkg] = "not installed"
    return info


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def inspect_local_model_dir(
    model_dir: str | Path,
    *,
    expected_vocab_size: int,
    expected_rope_theta: float,
    required_repetition_penalty: float,
    expected_special_tokens: dict[int, str],
) -> dict[str, Any]:
    """Analyze metadata JSON files from a local model directory."""
    root = Path(model_dir)
    if not root.is_dir():
        return {"accessible": False, "error": f"Directory not found: {root}"}
    config = _load_json_if_exists(root / "config.json")
    tok_cfg = _load_json_if_exists(root / "tokenizer_config.json")
    tok_json = _load_json_if_exists(root / "tokenizer.json")
    gen_cfg = _load_json_if_exists(root / "generation_config.json")
    if config is None:
        return {"accessible": False, "error": f"Missing config.json in {root}"}
    return {
        "accessible": True,
        "local_dir": str(root),
        "config": analyze_config(
            config,
            expected_vocab_size=expected_vocab_size,
            expected_rope_theta=expected_rope_theta,
        ),
        "tokenizer": analyze_tokenizer_files(
            tok_cfg,
            tok_json,
            expected_special_tokens=expected_special_tokens,
        ),
        "generation_config": analyze_generation_config(
            gen_cfg,
            required_repetition_penalty=required_repetition_penalty,
        ),
    }


def parse_mlx_generate_output(stdout: str) -> dict[str, Any]:
    """Parse verbose output from `mlx_lm.generate` into text and throughput metrics."""
    blocks = stdout.split("==========")
    generated_text = blocks[1].strip() if len(blocks) >= 3 else stdout.strip()

    prompt_match = re.search(
        r"Prompt:\s*(\d+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec", stdout
    )
    gen_match = re.search(
        r"Generation:\s*(\d+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec", stdout
    )
    mem_match = re.search(r"Peak memory:\s*([\d.]+)\s*GB", stdout)

    return {
        "output": generated_text,
        "prompt_tokens": int(prompt_match.group(1)) if prompt_match else None,
        "prompt_tps": float(prompt_match.group(2)) if prompt_match else None,
        "generation_tokens": int(gen_match.group(1)) if gen_match else None,
        "generation_tps": float(gen_match.group(2)) if gen_match else None,
        "peak_memory_gb": float(mem_match.group(1)) if mem_match else None,
    }


def _download_json_if_exists(repo_id: str, filename: str) -> dict[str, Any] | None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        local_path = hf_hub_download(repo_id=repo_id, filename=filename)
    except EntryNotFoundError:
        return None
    with Path(local_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def inspect_hf_repo(
    repo_id: str,
    *,
    expected_vocab_size: int,
    expected_rope_theta: float,
    required_repetition_penalty: float,
    expected_special_tokens: dict[int, str],
    is_reference_reasoning: bool = False,
) -> dict[str, Any]:
    """Fetch metadata JSONs from a Hugging Face repo and analyze them."""
    try:
        config = _download_json_if_exists(repo_id, "config.json")
        tok_cfg = _download_json_if_exists(repo_id, "tokenizer_config.json")
        tok_json = _download_json_if_exists(repo_id, "tokenizer.json")
        gen_cfg = _download_json_if_exists(repo_id, "generation_config.json")
    except Exception as exc:
        return {
            "accessible": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    result: dict[str, Any] = {
        "accessible": True,
        "config": (
            analyze_config(
                config,
                expected_vocab_size=expected_vocab_size,
                expected_rope_theta=expected_rope_theta,
            )
            if config
            else None
        ),
        "tokenizer": analyze_tokenizer_files(
            tok_cfg,
            tok_json,
            expected_special_tokens=expected_special_tokens,
        ),
        "generation_config": analyze_generation_config(
            gen_cfg,
            required_repetition_penalty=required_repetition_penalty,
        ),
    }
    if is_reference_reasoning:
        result["reasoning_template"] = analyze_reasoning_template(tok_cfg, tok_json)
    return result


def search_mlx_candidates(queries: list[str], limit_per_query: int = 10) -> list[dict[str, Any]]:
    """Search Hugging Face Hub for community Bilge-9B MLX conversions and measure their sizes."""
    from huggingface_hub import HfApi

    api = HfApi()
    seen: dict[str, dict[str, Any]] = {}
    for query in queries:
        try:
            models = list(api.list_models(search=query, limit=limit_per_query, sort="downloads"))
        except Exception:
            continue
        for m in models:
            repo_id = m.id
            low = repo_id.lower()
            if "bilge" not in low or "9b" not in low:
                continue
            if "mlx" not in low and "mesutfelat" not in low:
                continue
            if repo_id in seen:
                continue
            total_bytes: int | None = None
            notes_parts: list[str] = []
            try:
                info = api.model_info(repo_id, files_metadata=True)
                sizes = [s.size for s in (info.siblings or []) if s.size is not None]
                total_bytes = sum(sizes) if sizes else None
                cfg = _download_json_if_exists(repo_id, "config.json")
                if cfg and isinstance(cfg.get("quantization"), dict):
                    q = cfg["quantization"]
                    bits = q.get("bits")
                    gs = q.get("group_size")
                    notes_parts.append(f"bits={bits}, group_size={gs}")
                    lm_head_q = q.get("lm_head")
                    if isinstance(lm_head_q, dict):
                        notes_parts.append(f"lm_head={lm_head_q.get('bits')}-bit")
                    elif any("lm_head" in str(k) for k in q):
                        notes_parts.append("mixed lm_head")
            except Exception:
                pass
            seen[repo_id] = {
                "repo_id": repo_id,
                "total_bytes": total_bytes,
                "downloads": getattr(m, "downloads", None),
                "likes": getattr(m, "likes", None),
                "notes": ", ".join(notes_parts) if notes_parts else "—",
            }
    return sorted(
        seen.values(),
        key=lambda item: (item["downloads"] or 0, item["likes"] or 0),
        reverse=True,
    )


def _render_model_metadata_block(
    lines: list[str], status: dict[str, Any], heading_prefix: str
) -> None:
    cfg = status.get("config") or {}
    tok = status.get("tokenizer") or {}
    gen = status.get("generation_config") or {}
    lines.extend([
        f"### {heading_prefix}.1 `config.json`",
        "",
        "| Parametre | Değer | Durum / Not |",
        "|---|---|---|",
        f"| `model_type` | `{cfg.get('model_type')}` | Mimari: `{cfg.get('architectures')}` |",
        f"| `vocab_size` | `{cfg.get('vocab_size')}` | {'✅ 144.000 eşleşiyor' if cfg.get('vocab_size_matches') else '⚠️ Beklenenden farklı'} |",
        f"| `tie_word_embeddings` | `{cfg.get('tie_word_embeddings')}` | Faz 2 ve Faz 6 (`lm_head` eğitimi) için kritik |",
        f"| `max_position_embeddings` | `{cfg.get('max_position_embeddings')}` | Bağlam uzunluğu |",
        f"| `rope_theta` | `{cfg.get('rope_theta')}` | {'✅ 1e6 doğrulandı' if cfg.get('rope_theta_matches') else '⚠️ 1e6 değil, kontrol et'} |",
        f"| `hidden_size` / `num_hidden_layers` | `{cfg.get('hidden_size')}` / `{cfg.get('num_hidden_layers')}` | heads: `{cfg.get('num_attention_heads')}` / kv: `{cfg.get('num_key_value_heads')}` |",
    ])
    if cfg.get("quantization"):
        lines.append(f"| `quantization` | `{cfg.get('quantization')}` | MLX nicemleme yapılandırması |")
    lines.extend([
        "",
        f"### {heading_prefix}.2 `tokenizer_config.json` & `tokenizer.json`",
        "",
        f"- `chat_template` var mı?: **{'Evet' if tok.get('has_chat_template') else 'Hayır'}**",
        f"- `bos_token`: `{tok.get('bos_token')}` · `eos_token`: `{tok.get('eos_token')}` · `pad_token`: `{tok.get('pad_token')}`",
        f"- Toplam `added_tokens`: `{tok.get('added_token_count')}` (reserved sayısı: `{tok.get('reserved_token_count')}`, `<think>` özel token var mı: `{tok.get('has_think_special_token')}`)",
        "",
        "| Token ID | Beklenen | Gerçek | Eşleşme |",
        "|---|---|---|---|",
    ])
    for tid, check in sorted((tok.get("token_checks") or {}).items()):
        icon = "✅" if check["matches"] else "❌"
        lines.append(
            f"| `{tid}` | `{check['expected']}` | `{check['actual']}` | {icon} |"
        )
    lines.extend([
        "",
        f"### {heading_prefix}.3 `generation_config.json`",
        "",
        f"- Dosya mevcut mu?: `{'Evet' if gen.get('present') else 'Hayır'}`",
        f"- `repetition_penalty`: `{gen.get('repetition_penalty')}` "
        + (
            "⚠️ **1.0 değil! Projede her yerde `repetition_penalty=1.0` zorlanmalı.**"
            if gen.get("needs_rp_override")
            else "✅ 1.0 veya tanımsız (projede yine de açıkça 1.0 verilecek)"
        ),
        f"- `do_sample`: `{gen.get('do_sample')}` · `temperature`: `{gen.get('temperature')}` · `top_p`: `{gen.get('top_p')}`",
        f"- `bos_token_id`: `{gen.get('bos_token_id')}` · `eos_token_id`: `{gen.get('eos_token_id')}` · `pad_token_id`: `{gen.get('pad_token_id')}`",
        "",
    ])


def render_model_facts_markdown(
    *,
    base_repo: str,
    base_status: dict[str, Any],
    ref_repo: str,
    ref_status: dict[str, Any],
    mlx_candidates: list[dict[str, Any]],
    env_info: dict[str, str],
    local_mlx_label: str | None = None,
    local_mlx_status: dict[str, Any] | None = None,
    smoke_benchmark: dict[str, Any] | None = None,
) -> str:
    """Render Faz 0 model inspection findings as a Markdown report."""
    lines: list[str] = [
        "# Model Ön Kontrol Raporu (`reports/model_facts.md`)",
        "",
        "## 1. Ortam Bilgisi",
        "",
        "| Alan | Değer |",
        "|---|---|",
    ]
    for k, v in env_info.items():
        lines.append(f"| `{k}` | `{v}` |")

    lines.extend(["", f"## 2. Temel Model: `{base_repo}`", ""])
    if not base_status.get("accessible"):
        lines.extend([
            "> [!WARNING]",
            f"> `{base_repo}` reposuna erişilemedi: `{base_status.get('error', 'bilinmeyen hata')}`.",
            "> Gated model için Hugging Face sayfasında lisansı kabul edip `uv run hf auth login` çalıştırdıktan sonra `uv run python scripts/inspect_model.py` yeniden çalıştırılmalıdır.",
            "",
        ])
    else:
        _render_model_metadata_block(lines, base_status, "2")

    if local_mlx_status and local_mlx_status.get("accessible"):
        lines.extend([
            f"## 2B. Yerel MLX Modeli: `{local_mlx_label or local_mlx_status.get('local_dir')}`",
            "",
        ])
        _render_model_metadata_block(lines, local_mlx_status, "2B")

    lines.extend([f"## 3. Referans Akıl Yürütme Modeli: `{ref_repo}`", ""])
    if not ref_status.get("accessible"):
        lines.append(
            f"- Erişilemedi: `{ref_status.get('error', 'bilinmeyen hata')}`"
        )
    else:
        rt = ref_status.get("reasoning_template") or {}
        rcfg = ref_status.get("config") or {}
        rgen = ref_status.get("generation_config") or {}
        lines.extend([
            f"- `chat_template` var mı?: **{'Evet' if rt.get('has_chat_template') else 'Hayır'}**",
            f"- Şablonda `think` geçiyor mu?: `{rt.get('template_mentions_think')}`",
            f"- `<think>` / `</think>` özel token mı?: `{rt.get('think_is_special_token')}` (`{rt.get('think_related_added_tokens')}`)",
            f"- Kodlama biçimi: **`{rt.get('encoding_style')}`**",
            f"- `tie_word_embeddings`: `{rcfg.get('tie_word_embeddings')}` · `vocab_size`: `{rcfg.get('vocab_size')}` · `rope_theta`: `{rcfg.get('rope_theta')}`",
            f"- `generation_config.repetition_penalty`: `{rgen.get('repetition_penalty')}`",
            "",
        ])
        if rt.get("chat_template"):
            lines.extend([
                "```jinja2",
                str(rt["chat_template"]),
                "```",
                "",
            ])

    lines.extend(["## 4. Topluluk MLX Adayları (İndirme Öncesi Boyut Özeti)", ""])
    if not mlx_candidates:
        lines.append("- HF Hub aramasında MLX adayı bulunamadı (ağ veya erişim kontrolü gerekli).")
    else:
        lines.extend([
            "| Repo | Tahmini Boyut | İndirme | Beğeni | Quantization Notu |",
            "|---|---|---|---|---|",
        ])
        for cand in mlx_candidates:
            lines.append(
                f"| `{cand['repo_id']}` | {format_bytes_gb(cand.get('total_bytes'))} | "
                f"{cand.get('downloads', '—')} | {cand.get('likes', '—')} | {cand.get('notes', '—')} |"
            )

    if smoke_benchmark:
        lines.extend([
            "",
            "## 5. Mac MLX Hız ve Tamamlama Testi",
            "",
            f"- Model: `{smoke_benchmark.get('model')}`",
            f"- Prompt: `{smoke_benchmark.get('prompt')}`",
            f"- Prompt tok/s: `{smoke_benchmark.get('prompt_tps')}` · Generation tok/s: `{smoke_benchmark.get('generation_tps')}`",
            f"- Peak memory: `{smoke_benchmark.get('peak_memory_gb')}` GB",
            f"- Çıktı: `{smoke_benchmark.get('output')}`",
        ])

    lines.append("")
    return "\n".join(lines)
