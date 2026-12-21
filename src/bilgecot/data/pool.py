"""Faz 3 question pool assembly: download gate, license enforcement, gold recovery, dedup, reports."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml
from datasketch import MinHash, MinHashLSH

from bilgecot.answers import (
    _extract_all_boxed,
    _normalize_expr_text,
    _wrap_latex_dollar,
    answers_equal,
    compare_answers,
    extract_answer,
    normalize_number,
)
from bilgecot.data.decontam import (
    YKS_PENDING_WARNING,
    extract_number_signature,
    normalize_for_decontam,
)


class DownloadSizeLimitError(RuntimeError):
    """Raised when total planned download size exceeds the configured maximum (5 GiB)."""


_MULTI_SUBQ_LABELS_RE = re.compile(
    r"(?:^|\n|\s)(?:\(?[a-e]\)|[a-e]\))\s+\S+.*?(?:\n|\s)(?:\(?[b-e]\)|[b-e]\))\s+\S+",
    flags=re.IGNORECASE | re.DOTALL,
)
_MULTI_ROMAN_RE = re.compile(
    r"(?:^|\n|\s)(?:i\)|ii\)|iii\))",
    flags=re.IGNORECASE,
)
_CHOICE_GOLD_RE = re.compile(r"^\(?([A-Ea-e])\)?$")
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?\d+[.,]\d+$")
_FRAC_RE = re.compile(r"^-?\d+\s*/\s*\d+$|^\\d?frac\{-?\d+\}\{-?\d+\}$")

_DIFFICULTY_MAP: dict[str, float] = {
    "elementary": 0.25,
    "middle school": 0.35,
    "high school": 0.55,
    "competition": 0.85,
    "olympiad": 0.90,
    "university": 0.75,
    "college": 0.75,
    "graduate": 0.90,
    "easy": 0.30,
    "medium": 0.55,
    "hard": 0.80,
    "very hard": 0.95,
}

_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "science": (
        "mol",
        "atm",
        "basınç",
        "sıcaklık",
        "volt",
        "amper",
        "direnç",
        "ivme",
        "kuvvet",
        "enerji",
        "hız",
        "elektrik",
        "kimya",
        "fizik",
        "biyoloji",
        "reaksiyon",
        "çözelti",
        "asit",
        "baz",
        "proton",
        "elektron",
        "hücre",
        "dna",
        "piston",
        "termodinamik",
    ),
    "code": (
        "python",
        "fonksiyon",
        "algoritma",
        "dizi",
        "kod",
        "program",
        "zaman karmaşıklığı",
        "def ",
    ),
    "logic": (
        "mantık",
        "önerme",
        "doğru-yanlış",
        "şövalye",
        "yalancı",
        "bulmaca",
    ),
}

_WEBINSTRUCT_CAT_TO_DOMAIN: dict[str, str] = {
    "mathematics": "math",
    "math": "math",
    "business": "math",
    "physics": "science",
    "chemistry": "science",
    "biology": "science",
    "earth science": "science",
    "astronomy": "science",
    "engineering": "science",
    "other stem": "science",
    "computer science": "code",
    "programming": "code",
    "economics": "math",
    "finance": "math",
    "accounting": "math",
    "statistics": "math",
    "logic": "logic",
}

_EQ_TAG_RE = re.compile(r"\{eq\}(.*?)\{/eq\}", flags=re.IGNORECASE | re.DOTALL)
_BROKEN_EQ_RE = re.compile(r"\{/?eq\}", flags=re.IGNORECASE)
_HASH_MATH_RE = re.compile(r"(?<!#)#([^#\n]+?)#(?!#)")
_ANSWER_LEAK_RE = re.compile(
    r"(?:^|[\s(\[])(?:cevap|cevabınız|yanıt|answer)\s*:\s*([^)\n\]]+)",
    flags=re.IGNORECASE,
)
_INSTRUCTION_CUES: tuple[str, ...] = (
    "yuvarla",
    "basamağa",
    "basamak",
    "ondalık",
    "cinsinden",
    "olarak",
    "verin",
    "yazın",
    "yazınız",
    "belirtin",
    "gösterin",
    "şeklinde",
    "ifade edin",
    "tam sayı",
    "birim",
    "örnek",
    "örn",
    "round",
    "decimal",
    "nearest",
    "format",
)
_SCI_NOTATION_RE = re.compile(
    r"(-?\d+(?:[.,]\d+)?)\s*(?:[x×*]\s*10\s*\^?\s*\{?\s*([+-]?\d+)\s*\}?|e([+-]?\d+))",
    flags=re.IGNORECASE,
)
_LATEX_TEXT_BLOCK_RE = re.compile(r"\\(?:text|mathrm|textbf|textit|operatorname)\{[^}]*\}")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_ALPHA_WORD_2_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]{2,}")
_EN_SENTENCE_CUES = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "cannot",
        "because",
        "therefore",
        "exists",
        "exist",
        "determined",
        "increases",
        "decreases",
        "remains",
        "constant",
        "possible",
        "impossible",
        "not",
        "does",
        "will",
        "would",
        "should",
        "have",
        "has",
        "that",
        "this",
        "neither",
        "depends",
        "real",
        "solution",
        "higher",
        "lower",
        "between",
        "because",
    }
)
_SINGLE_TEXT_GOLD_RE = re.compile(r"^\\text\{\s*[A-Za-zÇĞİÖŞÜçğıöşü0-9()\-]{1,24}\s*\}$")


_FORMFEED_LATEX_RE = re.compile(r"\x0c([A-Za-z]+)")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_TRACE_TEXT_FIELDS = ("reasoning_content", "final_answer", "content", "solution", "thought", "response")


def clean_control_chars_with_stats(text: str) -> tuple[str, dict[str, int]]:
    """Restore `\\x0c<letters>` -> `\\f<letters>` and drop other control chars (keep \\n and \\t)."""
    if not text:
        return "", {"fixed_formfeed": 0, "removed_control_chars": 0}
    fixed, n_ff = _FORMFEED_LATEX_RE.subn(r"\\f\1", text)
    cleaned, n_ctrl = _CONTROL_CHARS_RE.subn("", fixed)
    return cleaned, {"fixed_formfeed": n_ff, "removed_control_chars": n_ctrl}


def clean_question_text_with_stats(text: str) -> tuple[str, dict[str, int]]:
    """Restore `\\x0c<letters>` -> `\\f<letters>`, drop other control chars (keep \\n/\\t), and normalize markup."""
    if not text:
        return "", {"fixed_formfeed": 0, "removed_control_chars": 0}
    cleaned, stats = clean_control_chars_with_stats(text)
    cleaned = _EQ_TAG_RE.sub(lambda m: f"${m.group(1).strip()}$", cleaned)
    cleaned = _HASH_MATH_RE.sub(lambda m: f"${m.group(1).strip()}$", cleaned)
    return cleaned, stats


def clean_traces_control_chars(
    traces: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply `clean_control_chars_with_stats` to text fields inside each trace dict (non-mutating)."""
    tot_ff = 0
    tot_ctrl = 0
    cleaned_traces: list[dict[str, Any]] = []
    for tr in traces:
        copy = dict(tr)
        for field in _TRACE_TEXT_FIELDS:
            val = copy.get(field)
            if isinstance(val, str) and val:
                new_val, st = clean_control_chars_with_stats(val)
                copy[field] = new_val
                tot_ff += st["fixed_formfeed"]
                tot_ctrl += st["removed_control_chars"]
        cleaned_traces.append(copy)
    return cleaned_traces, {
        "trace_fixed_formfeed": tot_ff,
        "trace_removed_control_chars": tot_ctrl,
    }


def clean_question_text(text: str) -> str:
    """Normalize control chars and WebInstruct markup (`{eq}...{/eq}` and `#...#`) to LaTeX `$...$`."""
    cleaned, _ = clean_question_text_with_stats(text)
    return cleaned


def has_broken_markup(text: str | None) -> bool:
    """Return True if unclosed `{eq}` or `{/eq}` markup remains after `clean_question_text`."""
    if not text:
        return False
    return bool(_BROKEN_EQ_RE.search(text))


def build_kaggle_pool_export(
    main_deduped: list[dict[str, Any]],
    trans_deduped: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build pre-decontamination public pool export for Kaggle embeddings & easy filter.

    Includes both `main_deduped` (`pool_role="main"`) and `trans_deduped`
    (`pool_role="translation_ablation"`), without `split`, so re-running build_pool
    with Kaggle embeddings aligns every deduplicated candidate without missing IDs.
    """
    exported: list[dict[str, Any]] = []
    for role, bucket in (("main", main_deduped), ("translation_ablation", trans_deduped)):
        for rec in bucket:
            rid = str(rec.get("id") or "").strip()
            if not rid:
                raise ValueError(f"Record missing non-empty id in {role} pool export: {rec!r}")
            exported.append(
                {
                    "id": rid,
                    "source": rec.get("source"),
                    "license": rec.get("license"),
                    "domain": rec.get("domain"),
                    "pool_role": role,
                    "question": rec.get("question"),
                    "gold": rec.get("gold"),
                    "answer_type": rec.get("answer_type"),
                }
            )
    return exported


def _parse_loose_numeric(text: str) -> float | None:
    if not text:
        return None
    m = _SCI_NOTATION_RE.search(text)
    if m:
        base_str = m.group(1).replace(",", ".")
        exp_str = m.group(2) if m.group(2) is not None else m.group(3)
        try:
            return float(base_str) * (10.0 ** int(exp_str))
        except (ValueError, OverflowError):
            pass
    return normalize_number(text)


def has_answer_leak(question: str, gold: str | None = None) -> bool:
    """Detect when a question leaks its answer via 'Cevap: ...' / '(Cevap: ...)' / 'Cevabınız: ...'.

    Formatting/rounding instructions like '(Cevabınızı en yakın dolara yuvarlayınız)' return False.
    """
    if not question:
        return False
    gold_clean = clean_question_text(str(gold)).strip() if gold is not None else ""
    gold_num = _parse_loose_numeric(gold_clean) if gold_clean else None

    for m in _ANSWER_LEAK_RE.finditer(question):
        payload = m.group(1).strip(" .;:,-")
        if not payload:
            continue
        p_low = payload.replace("İ", "i").replace("I", "ı").lower()

        # Check direct equivalence against gold first
        if gold_clean:
            if answers_equal(payload, gold_clean, answer_type="expr"):
                return True
            p_num = _parse_loose_numeric(payload)
            if p_num is not None and gold_num is not None:
                denom = max(abs(gold_num), 1e-12)
                if abs(p_num - gold_num) / denom <= 0.02:
                    return True

        # Pure formatting / rounding instruction -> NOT a leak
        if any(cue in p_low for cue in _INSTRUCTION_CUES):
            continue

        # Short bare answer payload (number / expression / single choice letter) after 'Cevap:'
        tokens = payload.split()
        if len(tokens) <= 5 and (any(ch.isdigit() for ch in payload) or _CHOICE_GOLD_RE.match(payload)):
            return True

    return False


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def check_download_size_gate(
    file_specs: list[dict[str, Any]],
    *,
    max_bytes: int = 5 * 1024**3,
) -> int:
    """Verify total download size is <= max_bytes before any download begins."""
    total_bytes = sum(int(spec.get("size_bytes", 0)) for spec in file_specs)
    gb = total_bytes / (1024**3)
    limit_gb = max_bytes / (1024**3)
    print(f"Planned total download size: {gb:.3f} GB ({total_bytes / (1024**2):.1f} MB) / limit {limit_gb:.2f} GB")
    if total_bytes > max_bytes:
        raise DownloadSizeLimitError(
            f"Planned download size ({gb:.2f} GB) exceeds limit ({limit_gb:.2f} GB / 5 GB). Aborting."
        )
    return total_bytes


def resolve_hf_file_specs(pool_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Query HF metadata (without downloading files) for every configured source & gold reference."""
    from huggingface_hub import HfApi

    api = HfApi()
    repo_to_files: dict[str, set[str]] = defaultdict(set)
    for src in pool_cfg.get("sources", []):
        for fname in src.get("files", []):
            repo_to_files[str(src["repo_id"])].add(str(fname))
    for ref in (pool_cfg.get("gold_references") or {}).values():
        for fname in ref.get("files", []):
            repo_to_files[str(ref["repo_id"])].add(str(fname))

    specs: list[dict[str, Any]] = []
    for repo_id, wanted in sorted(repo_to_files.items()):
        info = api.dataset_info(repo_id, files_metadata=True)
        size_by_name = {s.rfilename: int(s.size or 0) for s in (info.siblings or [])}
        for fname in sorted(wanted):
            if fname not in size_by_name:
                raise FileNotFoundError(f"File {fname!r} not found in HF dataset {repo_id!r}")
            specs.append(
                {
                    "repo_id": repo_id,
                    "filename": fname,
                    "size_bytes": size_by_name[fname],
                }
            )
    return specs


def download_pool_files(
    pool_cfg: dict[str, Any],
    *,
    force: bool = False,
) -> dict[tuple[str, str], Path]:
    """Check 5 GB gate first, then download configured source & reference files into raw_dir."""
    from huggingface_hub import hf_hub_download

    raw_dir = Path(pool_cfg.get("raw_dir", "data/raw"))
    max_bytes = int(pool_cfg.get("max_download_bytes", 5 * 1024**3))
    specs = resolve_hf_file_specs(pool_cfg)

    # Check total size of files that still need downloading (plus print full planned total)
    missing_specs: list[dict[str, Any]] = []
    resolved: dict[tuple[str, str], Path] = {}
    for spec in specs:
        repo_slug = spec["repo_id"].replace("/", "__")
        local_path = raw_dir / repo_slug / spec["filename"]
        resolved[(spec["repo_id"], spec["filename"])] = local_path
        if force or not local_path.is_file():
            missing_specs.append(spec)

    # Enforce hard 5 GB gate on full configured bundle AND missing downloads
    check_download_size_gate(specs, max_bytes=max_bytes)
    if missing_specs:
        check_download_size_gate(missing_specs, max_bytes=max_bytes)

    for spec in missing_specs:
        repo_id = spec["repo_id"]
        fname = spec["filename"]
        dest = resolved[(repo_id, fname)]
        dest.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset")
        if not dest.exists() or force:
            if dest.is_symlink() or dest.exists():
                dest.unlink()
            dest.symlink_to(Path(cached).resolve())
    return resolved


def enforce_license_policy(
    records: list[dict[str, Any]],
    allowed_licenses: list[str] | set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strictly require a non-empty allowed `license` field on every record."""
    allowed = {lic.strip().lower() for lic in allowed_licenses if lic and lic.strip()}
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for rec in records:
        raw_lic = rec.get("license")
        norm_lic = str(raw_lic).strip().lower() if isinstance(raw_lic, str) else ""
        if not norm_lic or norm_lic not in allowed:
            bad = dict(rec)
            bad["reject_reason"] = f"invalid_license:{norm_lic or 'missing'}"
            rejected.append(bad)
        else:
            ok = dict(rec)
            ok["license"] = norm_lic
            kept.append(ok)
    return kept, rejected


def parse_barandinho_gen_id(gen_id: str, source: str) -> tuple[str, str, str]:
    """Extract (question_key, source_item_id, gen_tag) from barandinho gen_id."""
    gid = (gen_id or "").strip()
    parts = gid.split("__")
    if len(parts) >= 3:
        prefix = parts[0]
        raw_item = parts[1]
        gen_tag = "__".join(parts[2:])
        # Strip repeated prefix like dapo_math_42 -> 42
        m = re.match(rf"^{re.escape(prefix)}_(.+)$", raw_item)
        item_id = m.group(1) if m else raw_item
        return f"{prefix}:{item_id}", item_id, gen_tag
    if len(parts) == 2:
        prefix, raw_item = parts
        m = re.match(r"^row(\d+)$", raw_item)
        item_id = m.group(1) if m else raw_item
        return f"{prefix}:{raw_item}", item_id, raw_item
    fallback = gid or f"{source}:unknown"
    return f"{source}:{fallback}", fallback, fallback


def group_barandinho_rows(
    rows: list[dict[str, Any]],
    *,
    source_name: str,
    license_name: str,
    default_domain: str = "math",
) -> list[dict[str, Any]]:
    """Group trace-level barandinho rows (`gen0..genN`) into question-level records with `traces`."""
    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for idx, row in enumerate(rows):
        question = str(row.get("user_prompt") or row.get("question") or "").strip()
        if not question:
            continue
        raw_src = str(row.get("source") or source_name)
        gen_id = str(row.get("gen_id") or f"{raw_src}__row{idx}")
        q_key, item_id, gen_tag = parse_barandinho_gen_id(gen_id, raw_src)
        rec_id = f"{source_name}:{item_id}" if not item_id.startswith("row") else f"{source_name}:{item_id}"

        trace = {
            "gen_id": gen_id,
            "gen_tag": gen_tag,
            "system_prompt": str(row.get("system_prompt") or ""),
            "reasoning_content": str(row.get("reasoning_content") or ""),
            "final_answer": str(row.get("final_answer") or ""),
            "verified": bool(row.get("verified", False)),
        }
        if q_key not in grouped:
            order.append(q_key)
            grouped[q_key] = {
                "id": rec_id,
                "source": source_name,
                "source_raw": raw_src,
                "source_item_id": item_id,
                "license": license_name,
                "question": question,
                "gold": None,
                "gold_source": None,
                "answer_type": "expr",
                "default_domain": default_domain,
                "domain": default_domain,
                "difficulty": 0.5,
                "split": None,
                "traces": [trace],
            }
        else:
            grouped[q_key]["traces"].append(trace)

    return [grouped[k] for k in order]


def load_barandinho_file(
    path: Path,
    *,
    source_name: str,
    license_name: str,
    default_domain: str = "math",
) -> tuple[list[dict[str, Any]], int]:
    """Stream a barandinho `.jsonl.gz` (or `.jsonl`) file and group into question-level records."""
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    grouped = group_barandinho_rows(
        rows,
        source_name=source_name,
        license_name=license_name,
        default_domain=default_domain,
    )
    return grouped, len(rows)


def load_openthoughts_tr_file(
    path: Path,
    *,
    source_name: str,
    license_name: str,
    default_domain: str = "math",
) -> tuple[list[dict[str, Any]], int]:
    """Load `selimc/OpenThoughts-TR-18k` JSONL into question-level records with parsed think/answer."""
    records: list[dict[str, Any]] = []
    raw_count = 0
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            s = line.strip()
            if not s:
                continue
            raw_count += 1
            row = json.loads(s)
            q = str(row.get("prompt") or row.get("question") or "").strip()
            resp = str(row.get("response") or "").strip()
            if not q or not resp:
                continue
            reasoning = ""
            final_ans = resp
            if "<|begin_of_thought|>" in resp and "<|end_of_thought|>" in resp:
                reasoning = resp.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0].strip()
                after = resp.split("<|end_of_thought|>", 1)[1]
                after = after.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
                final_ans = after
            elif "<think>" in resp and "</think>" in resp:
                reasoning = resp.split("<think>", 1)[1].split("</think>", 1)[0].strip()
                final_ans = resp.split("</think>", 1)[1].strip()
            records.append(
                {
                    "id": f"{source_name}:{idx}",
                    "source": source_name,
                    "source_raw": source_name,
                    "source_item_id": str(idx),
                    "license": license_name,
                    "question": q,
                    "gold": None,
                    "gold_source": None,
                    "answer_type": "expr",
                    "default_domain": default_domain,
                    "domain": default_domain,
                    "difficulty": 0.5,
                    "split": None,
                    "traces": [
                        {
                            "gen_id": f"{source_name}__row{idx}",
                            "gen_tag": f"row{idx}",
                            "system_prompt": "",
                            "reasoning_content": reasoning,
                            "final_answer": final_ans,
                            "verified": False,
                        }
                    ],
                }
            )
    return records, raw_count


def _extract_dapo_prompt_text(prompt_field: Any) -> str:
    if isinstance(prompt_field, str):
        return prompt_field
    if isinstance(prompt_field, list):
        parts: list[str] = []
        for item in prompt_field:
            if isinstance(item, dict) and item.get("content"):
                parts.append(str(item["content"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def load_dapo_math_reference(parquet_paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Load unique questions from `BytedTsinghua-SIA/DAPO-Math-17k` (deduping repeated RL epochs)."""
    ref_index: dict[str, dict[str, Any]] = {}
    seen_uuids: set[str] = set()
    unique_idx = 0
    for path in parquet_paths:
        table = pq.read_table(path)
        for row in table.to_pylist():
            extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
            uid = str(extra.get("index")) if extra.get("index") is not None else None
            if uid is not None:
                if uid in seen_uuids:
                    continue
                seen_uuids.add(uid)
            q_text = _extract_dapo_prompt_text(row.get("prompt") or row.get("question") or "")
            gt = None
            rm = row.get("reward_model")
            if isinstance(rm, dict) and rm.get("ground_truth") is not None:
                gt = str(rm["ground_truth"]).strip()
            elif row.get("answer") is not None:
                gt = str(row["answer"]).strip()
            entry = {
                "ref_idx": unique_idx,
                "question": q_text,
                "answer": gt,
                "answer_type": "expr",
                "category": "Mathematics",
                "difficulty": str(row.get("difficulty") or ""),
                "num_sig": extract_number_signature(q_text),
            }
            ref_index[str(unique_idx)] = entry
            unique_idx += 1
    return ref_index


def build_reference_number_index(
    ref_index: dict[str, dict[str, Any]],
) -> dict[float, list[str]]:
    """Build an inverted number-signature index for fast drifted-ID recovery."""
    inv: dict[float, list[str]] = defaultdict(list)
    for key, entry in ref_index.items():
        ns = entry.get("num_sig")
        if ns is None:
            ns = extract_number_signature(str(entry.get("question") or ""))
            entry["num_sig"] = ns
        for val in ns:
            inv[val].append(key)
    return inv


def load_webinstruct_reference(parquet_paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Load `TIGER-Lab/WebInstruct-verified` parquets into an index keyed by string `id`."""
    ref_index: dict[str, dict[str, Any]] = {}
    for path in parquet_paths:
        table = pq.read_table(path)
        for row in table.to_pylist():
            rid = row.get("id")
            if rid is None:
                continue
            q_text = str(row.get("question") or "")
            ans = row.get("answer")
            entry = {
                "question": q_text,
                "answer": str(ans).strip() if ans is not None else None,
                "answer_type": str(row.get("answer_type") or "expr"),
                "category": str(row.get("category") or ""),
                "difficulty": str(row.get("difficulty") or ""),
                "num_sig": extract_number_signature(q_text),
            }
            ref_index.setdefault(str(rid), entry)
    return ref_index


def infer_answer_type(gold: str | None, hint: str | None = None) -> str:
    """Normalize gold answer type into schema enum: int|float|frac|choice|expr|code."""
    if hint:
        h = hint.strip().lower()
        if h in {"int", "integer"}:
            return "int"
        if h in {"float", "decimal", "number", "numeric", "percentage", "percent"}:
            return "float"
        if h in {"frac", "fraction"}:
            return "frac"
        if h in {"choice", "multiple choice", "multiple_choice", "option"}:
            return "choice"
        if h in {"code"}:
            return "code"
        if h in {"expr", "expression", "matrix", "vector", "interval", "set", "tuple", "boolean"}:
            return "expr"
    if not gold:
        return "expr"
    s = gold.strip()
    if _CHOICE_GOLD_RE.match(s):
        return "choice"
    if _INT_RE.match(s):
        return "int"
    if _FLOAT_RE.match(s):
        return "float"
    if _FRAC_RE.match(s):
        return "frac"
    return "expr"


def _numbers_match(
    tr_nums: frozenset[float],
    en_nums: frozenset[float],
    *,
    min_jaccard: float = 0.5,
    allow_zero_number_id_match: bool = True,
) -> bool:
    if not tr_nums and not en_nums:
        return allow_zero_number_id_match
    if not tr_nums or not en_nums:
        return False
    inter = len(tr_nums & en_nums)
    union = len(tr_nums | en_nums)
    return (inter / union) >= min_jaccard


def _extract_boxed_from_trace(trace: dict[str, Any]) -> str | None:
    text = str(trace.get("final_answer") or "")
    boxed = _extract_all_boxed(text)
    if boxed:
        cand = boxed[-1].strip()
        return cand if cand else None
    return None


def resolve_gold_for_record(
    record: dict[str, Any],
    ref_index: dict[str, dict[str, Any]] | None,
    *,
    ref_name: str | None,
    cfg: dict[str, Any],
    ref_num_index: dict[float, list[str]] | None = None,
    enable_num_sig_search: bool = False,
) -> dict[str, Any]:
    """Attach verified `gold`, `answer_type`, and `gold_source` to a question-level record.

    1a. Direct lookup by `source_item_id` in `ref_index`, verified with question number overlap.
    1b. Optional drifted-ID recovery via number-signature search + verified trace `\\boxed{}` agreement.
    2. Fallback: if all verified traces agree on the same `\\boxed{}` answer, use consensus.
    """
    out = dict(record)
    min_num_jacc = float(cfg.get("min_number_jaccard", 0.5))
    allow_zero = bool(cfg.get("allow_zero_number_id_match", True))
    require_trace_agreement = bool(cfg.get("require_trace_agreement", True))
    webinstruct_drop_conflict = bool(cfg.get("webinstruct_drop_on_ref_conflict", True))
    webinstruct_rel_tol = float(cfg.get("webinstruct_rel_tol", 0.01))
    min_consensus = int(cfg.get("min_consensus_traces", 2))
    allow_single = bool(cfg.get("allow_single_verified_boxed", True))
    allow_unverified_self = bool(cfg.get("allow_unverified_self_answer", False))

    tr_nums = extract_number_signature(str(out.get("question") or ""))
    item_id = str(out.get("source_item_id") or "")
    src_name = str(out.get("source") or ref_name or "")
    is_webinstruct = "webinstruct" in src_name.lower() or ref_name == "webinstruct_verified"
    out["id_match_rejected_trace_conflict"] = False
    out["webinstruct_ref_trace_conflict"] = False

    # Pre-extract ONLY verified trace \boxed{} answers (unverified traces cannot become verified gold)
    traces = out.get("traces") or []
    verified_traces = [t for t in traces if t.get("verified") is True]
    boxed_answers: list[str] = []
    for t in verified_traces:
        ans = _extract_boxed_from_trace(t)
        if ans is not None:
            boxed_answers.append(ans)

    # 1a. Primary: direct ID lookup + number verification (+ trace agreement check if enabled)
    if ref_index and item_id and item_id in ref_index:
        ref_entry = ref_index[item_id]
        ref_ans = ref_entry.get("answer")
        en_nums = ref_entry.get("num_sig")
        if en_nums is None:
            en_nums = extract_number_signature(str(ref_entry.get("question") or ""))
        if ref_ans is not None and str(ref_ans).strip() and _numbers_match(
            tr_nums,
            en_nums,
            min_jaccard=min_num_jacc,
            allow_zero_number_id_match=allow_zero,
        ):
            raw_at = str(ref_entry.get("answer_type") or "")
            cand_gold = clean_question_text(str(ref_ans).strip())
            inferred_at = infer_answer_type(cand_gold, raw_at or None)
            trace_conflict = (
                require_trace_agreement
                and bool(boxed_answers)
                and not any(
                    compare_answers(
                        b,
                        cand_gold,
                        answer_type=inferred_at,
                        source=src_name,
                        rel_tol=webinstruct_rel_tol,
                    )
                    for b in boxed_answers
                )
            )
            if trace_conflict:
                out["id_match_rejected_trace_conflict"] = True
                if is_webinstruct and webinstruct_drop_conflict:
                    # On WebInstruct the reference ID is exact: do NOT fall back to trace consensus
                    out["webinstruct_ref_trace_conflict"] = True
                    out["gold"] = None
                    out["gold_source"] = "unresolved"
                    return out
            else:
                out["gold"] = cand_gold
                out["gold_source"] = ref_name or "reference"
                out["raw_answer_type"] = raw_at or None
                out["answer_type"] = inferred_at
                if ref_entry.get("category"):
                    out["source_category"] = str(ref_entry["category"])
                if ref_entry.get("difficulty"):
                    out["source_difficulty"] = str(ref_entry["difficulty"])
                return out

    # 1b. Drifted-ID recovery (e.g. DAPO-Math-17k where barandinho row index drifts by +N):
    # require BOTH high question number-signature Jaccard AND ground-truth agreement with verified \boxed{}
    if ref_index and (ref_num_index is not None or enable_num_sig_search) and tr_nums and boxed_answers:
        inv = ref_num_index if ref_num_index is not None else build_reference_number_index(ref_index)
        hit_counts: dict[str, int] = defaultdict(int)
        for v in tr_nums:
            for rkey in inv.get(v, ()):
                hit_counts[rkey] += 1
        item_int = int(item_id) if item_id.isdigit() else None
        best_candidates: list[tuple[float, int, str]] = []
        for rkey, shared in hit_counts.items():
            entry = ref_index[rkey]
            en_nums = entry.get("num_sig") or frozenset()
            union_len = len(tr_nums | en_nums)
            if union_len == 0:
                continue
            jacc = shared / union_len
            if jacc >= max(min_num_jacc, 0.75):
                r_int = int(rkey) if rkey.isdigit() else 10**9
                dist = abs(r_int - item_int) if item_int is not None else 0
                best_candidates.append((jacc, -dist, rkey))
        best_candidates.sort(reverse=True)
        for _, _, rkey in best_candidates[:10]:
            entry = ref_index[rkey]
            ref_ans = entry.get("answer")
            if not ref_ans or not str(ref_ans).strip():
                continue
            ref_ans_str = clean_question_text(str(ref_ans).strip())
            raw_at = str(entry.get("answer_type") or "")
            inferred_at = infer_answer_type(ref_ans_str, raw_at or None)
            if all(
                compare_answers(
                    b,
                    ref_ans_str,
                    answer_type=inferred_at,
                    source=src_name,
                    rel_tol=webinstruct_rel_tol,
                )
                for b in boxed_answers
            ):
                out["gold"] = ref_ans_str
                out["gold_source"] = ref_name or "reference"
                out["raw_answer_type"] = raw_at or None
                out["answer_type"] = inferred_at
                return out

    # 2. Fallback: unanimous \boxed{} across VERIFIED traces only
    if verified_traces and boxed_answers and len(boxed_answers) == len(verified_traces):
        anchor = clean_question_text(boxed_answers[0])
        inferred_at = infer_answer_type(anchor)
        if all(
            compare_answers(
                cand,
                anchor,
                answer_type=inferred_at,
                source=src_name,
                rel_tol=webinstruct_rel_tol,
            )
            for cand in boxed_answers[1:]
        ):
            if len(boxed_answers) >= min_consensus:
                out["gold"] = anchor
                out["gold_source"] = "consensus_boxed"
                out["answer_type"] = inferred_at
                return out
            if len(boxed_answers) == 1 and allow_single:
                out["gold"] = anchor
                out["gold_source"] = "single_verified_boxed"
                out["answer_type"] = inferred_at
                return out

    # 3. Unverified translation ablation fallback (explicit opt-in only -> self_answer_unverified)
    if allow_unverified_self and traces and not verified_traces:
        unverif_boxed = [ans for t in traces if (ans := _extract_boxed_from_trace(t)) is not None]
        if unverif_boxed and len(unverif_boxed) == len(traces):
            anchor = clean_question_text(unverif_boxed[0])
            if all(answers_equal(cand, anchor, answer_type="expr") for cand in unverif_boxed[1:]):
                out["gold"] = anchor
                out["gold_source"] = "self_answer_unverified"
                out["answer_type"] = infer_answer_type(anchor)
                return out

    out["gold"] = None
    out["gold_source"] = "unresolved"
    return out


def _math_verify_can_parse(gold_str: str) -> bool:
    """Return True iff `math_verify.parse` genuinely parses `gold_str` into a non-string symbolic object."""
    if _SINGLE_TEXT_GOLD_RE.match(gold_str):
        return True
    try:
        from math_verify import parse
    except Exception:
        return False
    g_norm = _normalize_expr_text(gold_str)
    try:
        parsed_tex = parse(_wrap_latex_dollar(g_norm))
        if parsed_tex and any(not isinstance(item, str) for item in parsed_tex):
            return True
        if "\\" not in gold_str and "\\" not in g_norm:
            parsed_raw = parse(g_norm)
            if parsed_raw and any(not isinstance(item, str) for item in parsed_raw):
                return True
    except Exception:
        return False
    return False


def _is_prose_or_english_sentence(
    gold_str: str,
    *,
    max_prose_words: int = 2,
    reject_english_sentence: bool = True,
) -> bool:
    # 1. Words outside \text{...} and LaTeX commands
    no_text = _LATEX_TEXT_BLOCK_RE.sub(" ", gold_str)
    no_cmd = _LATEX_CMD_RE.sub(" ", no_text)
    outside_words = _ALPHA_WORD_2_RE.findall(no_cmd)
    if len(outside_words) > max_prose_words:
        return True

    # 2. English sentence detection across the whole gold (including inside \text{})
    if reject_english_sentence:
        all_words = [w.lower() for w in _ALPHA_WORD_2_RE.findall(_LATEX_CMD_RE.sub(" ", gold_str))]
        if len(all_words) > max_prose_words and any(w in _EN_SENTENCE_CUES for w in all_words):
            return True
        if len(all_words) >= 2 and sum(1 for w in all_words if w in _EN_SENTENCE_CUES) >= 1 and len(all_words) >= 3:
            return True
        if len(all_words) >= 2 and all_words[0] in {"the", "cannot", "no", "it", "there", "this", "these"}:
            return True
        if len(all_words) >= 2 and any(w in {"cannot", "because", "therefore", "determined", "increases", "decreases"} for w in all_words):
            return True
    return False


def is_verifiable_record(
    record: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> bool:
    """Real verifiability check: rejects disallowed raw_answer_type, prose gold, and unparseable expr."""
    vcfg = cfg or {}
    disallowed_raw = {
        str(x).strip().lower()
        for x in vcfg.get("disallowed_raw_answer_types", ("string", "other", "list"))
    }
    max_prose_words = int(vcfg.get("max_prose_words", 2))
    reject_en = bool(vcfg.get("reject_english_sentence_gold", True))

    raw_at = str(record.get("raw_answer_type") or "").strip().lower()
    if raw_at and raw_at in disallowed_raw:
        return False

    answer_type = str(record.get("answer_type") or "expr").strip().lower()
    gold = record.get("gold")
    if answer_type == "code":
        tests = record.get("tests") or record.get("test_cases")
        return bool(gold and tests)
    if gold is None:
        return False
    gold_str = str(gold).strip()
    if not gold_str:
        return False

    if _is_prose_or_english_sentence(
        gold_str,
        max_prose_words=max_prose_words,
        reject_english_sentence=reject_en,
    ):
        return False

    if answer_type == "choice":
        return bool(_CHOICE_GOLD_RE.match(gold_str))
    if answer_type in {"int", "float", "frac"}:
        if normalize_number(gold_str) is not None or _parse_loose_numeric(gold_str) is not None:
            return True
        return _math_verify_can_parse(gold_str)
    # expr: must genuinely parse with math_verify (never vacuous gold == gold)
    return _math_verify_can_parse(gold_str)


def is_multi_subquestion(question: str, *, domain: str = "math") -> bool:
    """Reject math questions with multiple sub-parts ('a) ... b) ...') or multiple '?'."""
    if not question:
        return False
    if domain not in {"math", "science"}:
        return False
    if question.count("?") >= 2:
        return True
    if _MULTI_SUBQ_LABELS_RE.search(question):
        return True
    if len(_MULTI_ROMAN_RE.findall(question)) >= 2:
        return True
    return False


def _make_minhash(norm_text: str, *, num_perm: int = 128, shingle_size: int = 5) -> tuple[MinHash, set[str]]:
    mh = MinHash(num_perm=num_perm)
    shingles: set[str]
    if len(norm_text) <= shingle_size:
        shingles = {norm_text} if norm_text else set()
    else:
        shingles = {norm_text[i : i + shingle_size] for i in range(len(norm_text) - shingle_size + 1)}
    for sh in shingles:
        mh.update(sh.encode("utf-8"))
    return mh, shingles


def _merge_traces(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    existing_ids = {t.get("gen_id") for t in target.get("traces", []) if t.get("gen_id")}
    for tr in incoming.get("traces", []):
        gid = tr.get("gen_id")
        if gid and gid in existing_ids:
            continue
        target.setdefault("traces", []).append(tr)
        if gid:
            existing_ids.add(gid)


def _records_have_equal_gold(target: dict[str, Any], incoming: dict[str, Any]) -> bool:
    g1 = target.get("gold")
    g2 = incoming.get("gold")
    if g1 is None or g2 is None:
        return False
    a_type = str(target.get("answer_type") or incoming.get("answer_type") or "expr")
    return answers_equal(str(g1), str(g2), answer_type=a_type)


def deduplicate_questions(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministic question-level deduplication: SHA-256 + MinHash LSH (Jaccard >= threshold).

    - Sorts `lsh.query()` candidates by int index and selects the highest-Jaccard match
      (breaking ties by smallest index), ensuring byte-identical output across PYTHONHASHSEED.
    - Merges traces into the surviving record ONLY when both records have equal `gold`
      under `answers_equal`; otherwise drops the duplicate without merging traces and counts it.
    """
    threshold = float(cfg.get("minhash_threshold", 0.8))
    num_perm = int(cfg.get("minhash_num_perm", 128))
    shingle_size = int(cfg.get("minhash_shingle_size", 5))

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    hash_to_idx: dict[str, int] = {}
    kept: list[dict[str, Any]] = []
    kept_shingles: list[set[str]] = []

    dropped_exact = 0
    dropped_exact_gold_mismatch = 0
    dropped_minhash = 0
    dropped_minhash_gold_mismatch = 0

    for rec in records:
        norm = normalize_for_decontam(str(rec.get("question") or ""))
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()

        # 1. Exact normalized hash dedup (with gold equality check before merging traces)
        if digest in hash_to_idx:
            target = kept[hash_to_idx[digest]]
            if _records_have_equal_gold(target, rec):
                _merge_traces(target, rec)
            else:
                dropped_exact_gold_mismatch += 1
            dropped_exact += 1
            continue

        # 2. Deterministic MinHash LSH: sort candidates by int index, pick highest exact Jaccard (tie -> smallest idx)
        mh, shingles = _make_minhash(norm, num_perm=num_perm, shingle_size=shingle_size)
        best_idx: int | None = None
        best_jacc = -1.0
        if shingles:
            cand_idxs = sorted(int(k) for k in lsh.query(mh))
            for idx in cand_idxs:
                other = kept_shingles[idx]
                union = shingles | other
                if not union:
                    continue
                jacc = len(shingles & other) / len(union)
                if jacc >= threshold and jacc > best_jacc:
                    best_jacc = jacc
                    best_idx = idx

        if best_idx is not None:
            target = kept[best_idx]
            if _records_have_equal_gold(target, rec):
                _merge_traces(target, rec)
            else:
                dropped_minhash_gold_mismatch += 1
            dropped_minhash += 1
            continue

        new_idx = len(kept)
        rec_copy = dict(rec)
        rec_copy["traces"] = list(rec.get("traces", []))
        kept.append(rec_copy)
        kept_shingles.append(shingles)
        hash_to_idx[digest] = new_idx
        if shingles:
            lsh.insert(str(new_idx), mh)

    return kept, {
        "input": len(records),
        "kept": len(kept),
        "dropped_exact": dropped_exact,
        "dropped_exact_gold_mismatch": dropped_exact_gold_mismatch,
        "dropped_minhash": dropped_minhash,
        "dropped_minhash_gold_mismatch": dropped_minhash_gold_mismatch,
    }


def tag_domain_and_difficulty(record: dict[str, Any]) -> dict[str, Any]:
    """Assign `domain` (math|science|code|logic|if|unmapped) and numeric `difficulty` in [0, 1].

    Unknown non-empty `source_category` values are NEVER silently coerced into `default_domain`;
    they are explicitly tagged with `domain="unmapped"` and `unmapped_category=<original>`.
    """
    out = dict(record)
    domain = str(out.get("default_domain") or out.get("domain") or "math").lower()

    raw_src_cat = str(out.get("source_category") or "").strip()
    src_cat = raw_src_cat.lower()
    if src_cat:
        if src_cat in _WEBINSTRUCT_CAT_TO_DOMAIN:
            domain = _WEBINSTRUCT_CAT_TO_DOMAIN[src_cat]
            out["unmapped_category"] = None
        else:
            domain = "unmapped"
            out["unmapped_category"] = raw_src_cat
    elif out.get("source") == "barandinho_webinstruct":
        # Keyword heuristic ONLY when no source_category metadata exists
        q_low = str(out.get("question") or "").lower()
        for dom, kws in _DOMAIN_KEYWORDS.items():
            if any(kw in q_low for kw in kws):
                domain = dom
                break

    if domain not in {"math", "science", "code", "logic", "if", "unmapped"}:
        domain = "unmapped"
    out["domain"] = domain

    # 2. Difficulty score: pass_rate -> source_difficulty -> heuristic by question/trace complexity
    if out.get("pass_rate") is not None:
        pr = float(out["pass_rate"])
        diff = max(0.0, min(1.0, 1.0 - pr))
    elif str(out.get("source_difficulty") or "").strip().lower() in _DIFFICULTY_MAP:
        diff = _DIFFICULTY_MAP[str(out["source_difficulty"]).strip().lower()]
    elif isinstance(out.get("difficulty"), (int, float)) and out.get("difficulty") != 0.5:
        diff = max(0.0, min(1.0, float(out["difficulty"])))
    else:
        # Heuristic: DAPO-Math is competition math (~0.75); estimate via reasoning length when available
        base = 0.72 if "dapo_math" in str(out.get("source", "")) else 0.55
        traces = out.get("traces") or []
        if traces:
            avg_len = sum(len(str(t.get("reasoning_content") or "")) for t in traces) / len(traces)
            if avg_len >= 6000:
                base = min(0.95, base + 0.15)
            elif avg_len <= 1200:
                base = max(0.25, base - 0.15)
        diff = round(base, 3)

    out["difficulty"] = round(float(diff), 3)
    return out


def audit_raw_reference_agreement(
    raw_records: list[dict[str, Any]],
    *,
    ref_index: dict[str, dict[str, Any]],
    ref_name: str,
    source_name: str,
    cfg: dict[str, Any],
    ref_num_index: dict[float, list[str]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare verified traces directly against RAW reference answers (DAPO/WebInstruct parquet).

    Separates matching path into `direct_id_matched`, `num_sig_matched`, and `ref_not_found`:
      - `direct_id`: direct ID + number-signature check; classifies into `exact_match`, `tolerant_match`,
        or `conflict` (for drifted DAPO, a direct-ID conflict falls through to `num_sig` recovery first).
      - `num_sig`: uses the exact same build rule (`jacc >= max(min_num_jacc, 0.75)` AND verified traces
        agree with candidate ref answer); if no agreeing candidate exists, counts as `ref_not_found`
        (NOT `conflict`).
    """
    min_num_jacc = float(cfg.get("min_number_jaccard", 0.5))
    allow_zero = bool(cfg.get("allow_zero_number_id_match", True))
    rel_tol = float(cfg.get("webinstruct_rel_tol", 0.01))

    direct_id_matched = 0
    num_sig_matched = 0
    ref_not_found = 0
    exact_match = 0
    tolerant_match = 0
    conflict = 0
    conflicts: list[dict[str, Any]] = []

    def _search_num_sig_agreeing(
        tr_nums: frozenset[float],
        item_id: str,
        boxed: list[str],
    ) -> tuple[dict[str, Any], str] | None:
        if ref_num_index is None or not tr_nums:
            return None
        hit_counts: dict[str, int] = defaultdict(int)
        for v in tr_nums:
            for rkey in ref_num_index.get(v, ()):
                hit_counts[rkey] += 1
        item_int = int(item_id) if item_id.isdigit() else None
        best_candidates: list[tuple[float, int, str]] = []
        for rkey, shared in hit_counts.items():
            entry = ref_index[rkey]
            en_nums = entry.get("num_sig") or frozenset()
            union_len = len(tr_nums | en_nums)
            if union_len == 0:
                continue
            jacc = shared / union_len
            if jacc >= max(min_num_jacc, 0.75):
                r_int = int(rkey) if rkey.isdigit() else 10**9
                dist = abs(r_int - item_int) if item_int is not None else 0
                best_candidates.append((jacc, -dist, rkey))
        best_candidates.sort(reverse=True)
        for _, _, rkey in best_candidates[:10]:
            entry = ref_index[rkey]
            ref_ans = entry.get("answer")
            if not ref_ans or not str(ref_ans).strip():
                continue
            ref_ans_str = clean_question_text(str(ref_ans).strip())
            raw_at = str(entry.get("answer_type") or "")
            inferred_at = infer_answer_type(ref_ans_str, raw_at or None)
            if all(answers_equal(b, ref_ans_str, answer_type=inferred_at) for b in boxed):
                return entry, "exact"
            if all(
                compare_answers(b, ref_ans_str, answer_type=inferred_at, source=source_name, rel_tol=rel_tol)
                for b in boxed
            ):
                return entry, "tolerant"
        return None

    for rec in raw_records:
        traces = [t for t in (rec.get("traces") or []) if t.get("verified") is True]
        boxed = [a for t in traces if (a := _extract_boxed_from_trace(t)) is not None]
        if not boxed:
            continue

        item_id = str(rec.get("source_item_id") or "")
        tr_nums = extract_number_signature(str(rec.get("question") or ""))

        # 1. Direct ID + number-signature check
        direct_entry: dict[str, Any] | None = None
        cand_entry = ref_index.get(item_id) if item_id else None
        if cand_entry is not None and cand_entry.get("answer"):
            en_nums = cand_entry.get("num_sig")
            if en_nums is None:
                en_nums = extract_number_signature(str(cand_entry.get("question") or ""))
            if _numbers_match(tr_nums, en_nums, min_jaccard=min_num_jacc, allow_zero_number_id_match=allow_zero):
                direct_entry = cand_entry

        if direct_entry is not None:
            raw_ref_ans = clean_question_text(str(direct_entry["answer"]).strip())
            raw_at = str(direct_entry.get("answer_type") or "")
            inferred_at = infer_answer_type(raw_ref_ans, raw_at or None)

            if any(answers_equal(b, raw_ref_ans, answer_type=inferred_at) for b in boxed):
                direct_id_matched += 1
                exact_match += 1
                continue
            if any(
                compare_answers(b, raw_ref_ans, answer_type=inferred_at, source=source_name, rel_tol=rel_tol)
                for b in boxed
            ):
                direct_id_matched += 1
                tolerant_match += 1
                continue

            # For drifted DAPO indices, check num_sig path before calling direct_id a conflict
            if ref_num_index is not None:
                recovered = _search_num_sig_agreeing(tr_nums, item_id, boxed)
                if recovered is not None:
                    num_sig_matched += 1
                    if recovered[1] == "exact":
                        exact_match += 1
                    else:
                        tolerant_match += 1
                    continue

            direct_id_matched += 1
            conflict += 1
            conflicts.append(
                {
                    "id": str(rec.get("id") or ""),
                    "source": source_name,
                    "ref_name": ref_name,
                    "match_path": "direct_id",
                    "raw_answer_type": raw_at or inferred_at,
                    "raw_ref_answer": raw_ref_ans,
                    "trace_boxed": boxed,
                    "question": str(rec.get("question") or ""),
                }
            )
            continue

        # 2. num_sig path (only when ref_num_index is enabled, e.g. DAPO)
        recovered = _search_num_sig_agreeing(tr_nums, item_id, boxed)
        if recovered is not None:
            num_sig_matched += 1
            if recovered[1] == "exact":
                exact_match += 1
            else:
                tolerant_match += 1
        else:
            ref_not_found += 1

    matched_ref = direct_id_matched + num_sig_matched
    summary = {
        "source": source_name,
        "ref_name": ref_name,
        "direct_id_matched": direct_id_matched,
        "num_sig_matched": num_sig_matched,
        "ref_not_found": ref_not_found,
        "matched_ref": matched_ref,
        "exact_match": exact_match,
        "tolerant_match": tolerant_match,
        "conflict": conflict,
        "conflict_rate": (conflict / matched_ref) if matched_ref else 0.0,
    }
    return summary, conflicts


def compute_gold_trace_disagreement(
    records: list[dict[str, Any]],
    *,
    webinstruct_rel_tol: float = 0.01,
) -> list[dict[str, Any]]:
    """Measure per-(source, gold_source) fraction of records where NO verified trace matches `gold`."""
    buckets: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [total, conflicts]
    for rec in records:
        gold = rec.get("gold")
        if gold is None:
            continue
        traces = [t for t in (rec.get("traces") or []) if t.get("verified") is True]
        if not traces:
            continue
        src = str(rec.get("source") or "unknown")
        gs = str(rec.get("gold_source") or "unknown")
        atype = str(rec.get("answer_type") or "expr")
        gold_str = str(gold)

        trace_preds: list[str] = []
        for t in traces:
            ans = _extract_boxed_from_trace(t)
            if ans is None:
                ans = extract_answer(str(t.get("final_answer") or ""), answer_type=atype)
            if ans is not None:
                trace_preds.append(ans)

        buckets[(src, gs)][0] += 1
        matched = any(
            compare_answers(
                pred,
                gold_str,
                answer_type=atype,
                source=src,
                rel_tol=webinstruct_rel_tol,
            )
            for pred in trace_preds
        )
        if not matched:
            buckets[(src, gs)][1] += 1

    rows: list[dict[str, Any]] = []
    for (src, gs), (tot, conf) in sorted(buckets.items()):
        rows.append(
            {
                "source": src,
                "gold_source": gs,
                "total": tot,
                "conflicts": conf,
                "conflict_rate": (conf / tot) if tot else 0.0,
            }
        )
    return rows


def load_easy_flags(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load Kaggle `easy_flags.jsonl` keyed by record `id`.

    Validates non-empty `id`, strict boolean `easy`, and uniqueness (raises ValueError on duplicates).
    """
    flags: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            row = json.loads(s)
            rid = str(row.get("id") or "").strip()
            if not rid:
                raise ValueError(f"Line {line_no} in {path} is missing a non-empty 'id'.")
            if rid in flags:
                raise ValueError(f"Found duplicate id {rid!r} at line {line_no} in {path}.")
            easy_val = row.get("easy")
            if not isinstance(easy_val, bool):
                raise ValueError(
                    f"Line {line_no} (id={rid!r}) in {path} must have bool 'easy', got {easy_val!r}."
                )
            flags[rid] = {
                "easy_raw": easy_val,
                "easy_pred": row.get("pred"),
            }
    return flags


def apply_easy_flags(
    main_records: list[dict[str, Any]],
    easy_flags: dict[str, dict[str, Any]],
    *,
    trans_records: list[dict[str, Any]] | None = None,
    easy_rel_tol: float = 0.0001,
    easy_max_missing: int = 200,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recompute `easy` locally using `compare_answers(..., rel_tol=easy_rel_tol)`.

    - Keeps Kaggle's original decision in `easy_raw`.
    - Sets `easy = None` and `easy_reason = "choice_single_guess"` when `answer_type == "choice"`.
    - Sets `easy = None` and `easy_reason = "no_flag"` for IDs absent from `easy_flags`,
      raising `ValueError` if missing count exceeds `easy_max_missing`.
    - Nulls `easy`, `easy_raw`, `easy_pred`, `easy_reason` on `translation_ablation` records.
    - Never deletes records.
    """
    missing = [str(r["id"]) for r in main_records if str(r["id"]) not in easy_flags]
    if len(missing) > easy_max_missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"{len(missing)} pool record IDs missing from easy_flags exceeds easy_max_missing={easy_max_missing} (e.g. {preview})."
        )

    tagged_main: list[dict[str, Any]] = []
    for rec in main_records:
        copy = dict(rec)
        rid = str(copy["id"])
        if rid not in easy_flags:
            copy["easy"] = None
            copy["easy_raw"] = None
            copy["easy_pred"] = None
            copy["easy_reason"] = "no_flag"
            tagged_main.append(copy)
            continue
        entry = easy_flags[rid]
        raw_val = entry.get("easy_raw", entry.get("easy"))
        pred_val = entry.get("easy_pred")
        copy["easy_raw"] = bool(raw_val)
        copy["easy_pred"] = pred_val
        atype = str(copy.get("answer_type") or "expr").strip().lower()
        if atype == "choice":
            copy["easy"] = None
            copy["easy_reason"] = "choice_single_guess"
        else:
            gold_val = copy.get("gold")
            copy["easy"] = bool(
                pred_val is not None
                and gold_val is not None
                and compare_answers(
                    str(pred_val),
                    str(gold_val),
                    answer_type=atype,
                    source=copy.get("source"),
                    rel_tol=easy_rel_tol,
                )
            )
            copy["easy_reason"] = None
        tagged_main.append(copy)

    tagged_trans: list[dict[str, Any]] = []
    for rec in trans_records or []:
        copy = dict(rec)
        copy["easy"] = None
        copy["easy_raw"] = None
        copy["easy_pred"] = None
        copy["easy_reason"] = None
        tagged_trans.append(copy)

    return tagged_main, tagged_trans


def compute_easy_rate_stats(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate `easy_raw`, recomputed `easy`, `choice`->`None`, and `no_flag` counts by `(domain, source)`."""
    # [total, choice_none, no_flag, easy_raw, easy_new]
    buckets: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    for rec in records:
        has_raw = isinstance(rec.get("easy_raw"), bool)
        has_new = isinstance(rec.get("easy"), bool)
        reason = rec.get("easy_reason")
        is_choice_none = rec.get("easy") is None and reason == "choice_single_guess"
        is_no_flag = rec.get("easy") is None and reason == "no_flag"
        if not (has_raw or has_new or is_choice_none or is_no_flag):
            continue
        key = (str(rec.get("domain") or "unknown"), str(rec.get("source") or "unknown"))
        buckets[key][0] += 1
        if is_choice_none:
            buckets[key][1] += 1
        if is_no_flag:
            buckets[key][2] += 1
        if rec.get("easy_raw") is True:
            buckets[key][3] += 1
        if rec.get("easy") is True:
            buckets[key][4] += 1

    rows: list[dict[str, Any]] = []
    for (dom, src), (tot, choice_none, no_flag_cnt, easy_raw_cnt, easy_cnt) in sorted(buckets.items()):
        evaluated = tot - choice_none - no_flag_cnt
        rows.append(
            {
                "domain": dom,
                "source": src,
                "total": tot,
                "choice_none": choice_none,
                "no_flag": no_flag_cnt,
                "evaluated": evaluated,
                "easy_raw": easy_raw_cnt,
                "easy": easy_cnt,
                "easy_rate": (easy_cnt / evaluated) if evaluated else 0.0,
            }
        )
    return rows


def render_pool_report(
    *,
    source_stats: dict[str, dict[str, int]],
    gold_source_counts: dict[str, int],
    domain_counts: dict[str, int],
    split_counts: dict[str, int],
    eval_file_hashes: dict[str, str],
    yks_present: bool,
    decontam_stats: dict[str, Any],
    git_hash: str,
    seed: int,
    dedup_stats: dict[str, Any] | None = None,
    gold_trace_audit: list[dict[str, Any]] | None = None,
    raw_ref_audit: list[dict[str, Any]] | None = None,
    deferred_sources: list[dict[str, Any]] | None = None,
    source_domain_counts: dict[str, dict[str, int]] | None = None,
    unmapped_category_counts: dict[str, int] | None = None,
    easy_rate_stats: list[dict[str, Any]] | None = None,
    easy_keep_fraction: float | None = None,
    easy_rel_tol: float | None = None,
    translation_stats: dict[str, Any] | None = None,
    translation_dedup_stats: dict[str, Any] | None = None,
    translation_gold_source_counts: dict[str, int] | None = None,
    translation_decontam_stats: dict[str, Any] | None = None,
) -> str:
    """Render `reports/pool_report.md` with source × filter × domain tables and eval SHA-256 audit."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# Faz 3: Soru Havuzu ve Kirlenme Raporu (`reports/pool_report.md`)",
        "",
        f"- **Git hash:** `{git_hash}` · **Seed:** `{seed}` · **Tarih (UTC):** `{now_utc}`",
    ]
    if deferred_sources:
        parts = [
            f"`{item['repo_id']}` (lisans: `{item.get('license', 'unknown')}` — {item.get('reason', '')})"
            for item in deferred_sources
        ]
        lines.append("- **Kapsam dışı / ertelenen kaynaklar (v1):** " + "; ".join(parts) + ".")
    lines.append("")

    if not yks_present:
        lines.extend(
            [
                "> [!WARNING]",
                f"> **{YKS_PENDING_WARNING}** (`data/eval/yks/` boş veya mevcut değil; YKS metinleri yalnızca yerelde taranır ve hiçbir yere yüklenmez.)",
                "",
            ]
        )

    # 1. Source x Filter Funnel
    lines.extend(
        [
            "## 1. Kaynak × Filtre Sayım Tablosu (Ana Havuz — Soru Düzeyinde)",
            "",
            "| Kaynak | Ham Satır | Gruplu Soru | `fixed_formfeed` | `removed_control_chars` | `trace_fixed_formfeed` | `trace_removed_control_chars` | `broken_markup` | Lisans | `id_match_rejected_trace_conflict` | `webinstruct_ref_trace_conflict` | Gold Çözülen | `unverifiable_gold` | Doğrulanabilir | `answer_leak` | Çoklu Alt Soru Sonrası | Tekilleştirme Sonrası | Kirlenme Sonrası |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    totals: Counter[str] = Counter()
    keys = [
        "raw_rows",
        "questions",
        "fixed_formfeed",
        "removed_control_chars",
        "trace_fixed_formfeed",
        "trace_removed_control_chars",
        "broken_markup",
        "after_license",
        "id_match_rejected_trace_conflict",
        "webinstruct_ref_trace_conflict",
        "after_gold",
        "unverifiable_gold",
        "after_verifiable",
        "answer_leak",
        "after_subq",
        "after_dedup",
        "after_decontam",
    ]
    for src, st in source_stats.items():
        vals = [int(st.get(k, 0)) for k in keys]
        for k, v in zip(keys, vals, strict=True):
            totals[k] += v
        lines.append(f"| `{src}` | " + " | ".join(f"{v:,}" for v in vals) + " |")
    lines.append("| **Toplam** | " + " | ".join(f"**{totals[k]:,}**" for k in keys) + " |")
    lines.append("")
    if dedup_stats:
        lines.append(
            f"- **Ana havuz tekilleştirme:** `dropped_exact={int(dedup_stats.get('dropped_exact', 0)):,}` "
            f"(`dropped_exact_gold_mismatch={int(dedup_stats.get('dropped_exact_gold_mismatch', 0)):,}`), "
            f"`dropped_minhash={int(dedup_stats.get('dropped_minhash', 0)):,}` "
            f"(`dropped_minhash_gold_mismatch={int(dedup_stats.get('dropped_minhash_gold_mismatch', 0)):,}`)"
        )
        lines.append("")

    # 2. Gold Source Breakdown
    lines.extend(
        [
            "## 2. Gold Kaynağı Dağılımı (`gold_source` — Ana Havuz)",
            "",
            "| `gold_source` | Soru Sayısı |",
            "|---|---:|",
        ]
    )
    for gs, cnt in sorted(gold_source_counts.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"| `{gs}` | {cnt:,} |")
    lines.append("")

    if raw_ref_audit:
        lines.extend(
            [
                "### Ham Referans–İz Uyum Denetimi (DAPO / WebInstruct Parquet Karşılaştırması)",
                "",
                "| Kaynak | Referans | `direct_id` | `num_sig` | Referans Bulunamadı | Kesin Eşleşen | Toleransla Eşleşen | Çelişen | Çelişki Oranı |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in raw_ref_audit:
            rate_pct = 100.0 * float(row["conflict_rate"])
            lines.append(
                f"| `{row['source']}` | `{row['ref_name']}` | {int(row.get('direct_id_matched', 0)):,} | "
                f"{int(row.get('num_sig_matched', 0)):,} | {int(row.get('ref_not_found', 0)):,} | "
                f"{int(row['exact_match']):,} | {int(row['tolerant_match']):,} | "
                f"{int(row['conflict']):,} | {rate_pct:.2f}% |"
            )
        lines.append("")

    if gold_trace_audit:
        lines.extend(
            [
                "### Gold–İz Uyumsuzluk Denetimi (Doğrulanmış İzlerin Hiçbiri `gold` ile Uyuşmayanlar)",
                "",
                "| Kaynak | `gold_source` | Denetlenen Soru | Uyumsuz | Uyumsuzluk Oranı |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in gold_trace_audit:
            rate_pct = 100.0 * float(row["conflict_rate"])
            lines.append(
                f"| `{row['source']}` | `{row['gold_source']}` | {int(row['total']):,} | "
                f"{int(row['conflicts']):,} | {rate_pct:.2f}% |"
            )
        lines.append("")

    # 3. Source x Domain Cross-tab & Unmapped Categories & Splits
    lines.extend(
        [
            "## 3. Alan, Kaynak × Alan Çapraz Tablosu ve Bölmeler (`cold` / `rl` / `val`)",
            "",
        ]
    )
    if source_domain_counts:
        all_domains = sorted(
            {d for dom_map in source_domain_counts.values() for d in dom_map},
            key=lambda d: (-int(domain_counts.get(d, 0)), d),
        )
        lines.append("### Kaynak × Alan Çapraz Tablosu")
        lines.append("")
        lines.append("| Kaynak | " + " | ".join(f"`{d}`" for d in all_domains) + " | Toplam |")
        lines.append("|---|" + "|".join("---:" for _ in all_domains) + "|---:|")
        col_totals: Counter[str] = Counter()
        for src, dom_map in source_domain_counts.items():
            row_tot = sum(int(dom_map.get(d, 0)) for d in all_domains)
            for d in all_domains:
                col_totals[d] += int(dom_map.get(d, 0))
            lines.append(
                f"| `{src}` | "
                + " | ".join(f"{int(dom_map.get(d, 0)):,}" for d in all_domains)
                + f" | **{row_tot:,}** |"
            )
        grand_dom = sum(col_totals.values())
        lines.append(
            "| **Toplam** | "
            + " | ".join(f"**{col_totals[d]:,}**" for d in all_domains)
            + f" | **{grand_dom:,}** |"
        )
        lines.append("")
    else:
        lines.extend(["| Alan (`domain`) | Soru Sayısı |", "|---|---:|"])
        for dom, cnt in sorted(domain_counts.items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"| `{dom}` | {cnt:,} |")
        lines.append("")

    unmapped_total = sum(int(v) for v in (unmapped_category_counts or {}).values())
    lines.append(f"- **`unmapped_category` sayacı:** `{unmapped_total:,}`")
    if unmapped_category_counts:
        top_unmapped = ", ".join(
            f"`{cat}` ({cnt:,})"
            for cat, cnt in sorted(unmapped_category_counts.items(), key=lambda x: (-x[1], x[0]))
        )
        lines.append(f"  - Kategoriler: {top_unmapped}")
    lines.append("")

    lines.extend(
        [
            "### Bölmeler (`cold` / `rl` / `val`)",
            "",
            "> **Not (`rl` bölmesi):** Faz 3'te `rl` ve `val` bölmeleri her `(domain, source)` katmanından orantılı ve rastgele (`seed` sabit) ayrılmıştır; böylece `cold` bölmesinin DAPO matematik kapsamı korunur. Gerçek zor/öğrenilebilir RL seçimi Faz 4 `pass_rate` sinyaliyle yapılacaktır.",
            "",
            "| Bölme (`split`) | Soru Sayısı |",
            "|---|---:|",
        ]
    )
    for sp in ("cold", "rl", "val"):
        lines.append(f"| `{sp}` | {int(split_counts.get(sp, 0)):,} |")
    lines.append("")

    if easy_rate_stats:
        keep_frac_txt = f"{float(easy_keep_fraction):.2f}" if easy_keep_fraction is not None else "1.00"
        tol_txt = f"{float(easy_rel_tol):g}" if easy_rel_tol is not None else "0.0001"
        lines.extend(
            [
                "### Kolay Soru (`easy=true`) Oranları (`domain` × `source`)",
                "",
                f"- **`easy_keep_fraction`:** `{keep_frac_txt}` · **`easy_rel_tol`:** `{tol_txt}` (`easy=true` kayıtlar havuzdan silinmedi, yalnızca yerelde yeniden hesaplanıp işaretlendi; `answer_type=choice` kayıtlarında `easy=None` / `choice_single_guess`.)",
                "",
                "| Alan (`domain`) | Kaynak | Toplam | `choice`→`None` | `no_flag` | Değerlendirilen | `easy_raw` | `easy` (yeni) | Oran |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        tot_n = 0
        tot_ch = 0
        tot_nf = 0
        tot_ev = 0
        tot_raw = 0
        tot_e = 0
        for row in easy_rate_stats:
            n = int(row["total"])
            ch = int(row.get("choice_none", 0))
            nf = int(row.get("no_flag", 0))
            ev = int(row.get("evaluated", n - ch - nf))
            er = int(row.get("easy_raw", 0))
            e = int(row["easy"])
            tot_n += n
            tot_ch += ch
            tot_nf += nf
            tot_ev += ev
            tot_raw += er
            tot_e += e
            rate_pct = 100.0 * float(row["easy_rate"])
            lines.append(
                f"| `{row['domain']}` | `{row['source']}` | {n:,} | {ch:,} | {nf:,} | {ev:,} | {er:,} | {e:,} | {rate_pct:.2f}% |"
            )
        overall_pct = (100.0 * tot_e / tot_ev) if tot_ev else 0.0
        lines.append(
            f"| **Toplam** | | **{tot_n:,}** | **{tot_ch:,}** | **{tot_nf:,}** | **{tot_ev:,}** | **{tot_raw:,}** | **{tot_e:,}** | **{overall_pct:.2f}%** |"
        )
        lines.append("")

    # 4. Translation Ablation Pool (if present)
    if translation_stats:
        lines.extend(
            [
                "## 4. Çeviri Ablation Havuzu (Ayrı Tutulur — `S1K-trans` / A5)",
                "",
                "| Kaynak | Ham Satır | `fixed_formfeed` | `removed_control_chars` | `trace_fixed_formfeed` | `trace_removed_control_chars` | `broken_markup` | Gold Çözülen | `unverifiable_gold` | Doğrulanabilir | `answer_leak` | Tekilleştirme Sonrası | Kirlenme Sonrası |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for src, st in translation_stats.items():
            lines.append(
                f"| `{src}` | {int(st.get('raw_rows', 0)):,} | {int(st.get('fixed_formfeed', 0)):,} | "
                f"{int(st.get('removed_control_chars', 0)):,} | {int(st.get('trace_fixed_formfeed', 0)):,} | "
                f"{int(st.get('trace_removed_control_chars', 0)):,} | {int(st.get('broken_markup', 0)):,} | "
                f"{int(st.get('after_gold', 0)):,} | {int(st.get('unverifiable_gold', 0)):,} | "
                f"{int(st.get('after_verifiable', 0)):,} | {int(st.get('answer_leak', 0)):,} | "
                f"{int(st.get('after_dedup', 0)):,} | {int(st.get('after_decontam', 0)):,} |"
            )
        lines.append("")
        if translation_dedup_stats:
            lines.append(
                f"- **Çeviri havuzu tekilleştirme:** `dropped_exact={int(translation_dedup_stats.get('dropped_exact', 0)):,}` "
                f"(`dropped_exact_gold_mismatch={int(translation_dedup_stats.get('dropped_exact_gold_mismatch', 0)):,}`), "
                f"`dropped_minhash={int(translation_dedup_stats.get('dropped_minhash', 0)):,}` "
                f"(`dropped_minhash_gold_mismatch={int(translation_dedup_stats.get('dropped_minhash_gold_mismatch', 0)):,}`)"
            )
        if translation_gold_source_counts:
            gs_str = ", ".join(
                f"`{k}`: `{v:,}`"
                for k, v in sorted(translation_gold_source_counts.items(), key=lambda x: (-x[1], x[0]))
            )
            lines.append(f"- **Çeviri havuzu `gold_source`:** {gs_str} (izler doğrulanmamış / `verified=False`).")
        if translation_decontam_stats:
            lines.append(
                f"- **Çeviri havuzu kirlenme elenen:** `{translation_decontam_stats.get('flagged_total', 0)}` "
                f"(13-gram: `{translation_decontam_stats.get('flagged_ngram', 0)}`, "
                f"sayı imzası: `{translation_decontam_stats.get('flagged_number_signature', 0)}`, "
                f"anlamsal kosinüs: `{translation_decontam_stats.get('flagged_semantic', 0)}`, "
                f"`manual_review`: `{translation_decontam_stats.get('flagged_manual_review', 0)}`)"
            )
        lines.append("")

    # 5. Decontamination Summary & Checked Eval File SHA-256 Hashes
    lines.extend(
        [
            "## 5. Kirlenme Kontrolü ve Taranan Eval Dosyaları (SHA-256)",
            "",
            f"- **Ana havuz elenen:** `{decontam_stats.get('flagged_total', 0)}` "
            f"(13-gram: `{decontam_stats.get('flagged_ngram', 0)}`, "
            f"sayı imzası: `{decontam_stats.get('flagged_number_signature', 0)}`, "
            f"anlamsal kosinüs: `{decontam_stats.get('flagged_semantic', 0)}`, "
            f"`manual_review`: `{decontam_stats.get('flagged_manual_review', 0)}`)",
            f"- **YKS durumu:** {'✅ Tarandı' if yks_present else f'⏳ {YKS_PENDING_WARNING}'}",
            "",
            "| Eval Dosyası (`data/eval/`) | SHA-256 |",
            "|---|---|",
        ]
    )
    for rel, digest in sorted(eval_file_hashes.items()):
        lines.append(f"| `{rel}` | `{digest}` |")
    lines.append("")

    return "\n".join(lines)
