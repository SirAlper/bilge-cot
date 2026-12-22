"""Faz 3 decontamination: 13-gram overlap, Turkish number-signature matching, and local cosine check."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from bilgecot.answers import answers_equal, normalize_number

YKS_PENDING_WARNING = "YKS kontrolü bekliyor, Faz 9 öncesi yeniden çalıştır"

_LATEX_FRAC_RE = re.compile(r"\\d?frac\{\s*(-?\d+(?:[.,]\d+)?)\s*\}\{\s*(-?\d+(?:[.,]\d+)?)\s*\}")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_PLAIN_FRAC_RE = re.compile(r"(?<![\w.])(-?\d+)\s*/\s*(\d+)(?![\w.])")
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-zÇĞİÖŞÜçğıöşü])"
    r"-?(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
    r"(?![A-Za-zÇĞİÖŞÜçğıöşü\d])"
)
_WORD_RE = re.compile(r"[a-zçğıöşü0-9]+", flags=re.IGNORECASE)
_ALPHA_WORD_RE = re.compile(r"[a-zçğıöşü]+", flags=re.IGNORECASE)

_TR_STOPWORDS = frozenset(
    {
        "bir",
        "ve",
        "ile",
        "bu",
        "şu",
        "o",
        "için",
        "göre",
        "kaç",
        "kaçtır",
        "nedir",
        "olan",
        "olarak",
        "ise",
        "var",
        "vardır",
        "en",
        "da",
        "de",
        "ta",
        "te",
        "mi",
        "mı",
        "mu",
        "mü",
        "tane",
        "tanesi",
        "adet",
        "toplam",
        "bulunuz",
        "bulun",
        "hesaplayınız",
        "hesaplayın",
        "olduğuna",
        "şekilde",
        "kadar",
        "kadarı",
        "kalan",
        "kalanı",
        "geriye",
        "sayısı",
        "sayısını",
        "bunların",
        "her",
        "tüm",
        "daha",
        "çok",
        "az",
        "son",
        "ilk",
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "are",
        "was",
        "were",
        "what",
        "find",
        "how",
        "many",
    }
)


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_for_decontam(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation into space-separated alphanumeric tokens."""
    if not text:
        return ""
    lowered = text.replace("İ", "i").replace("I", "ı").lower()
    return " ".join(_WORD_RE.findall(lowered))


def extract_word_ngrams(text: str, n: int = 13, short_min_words: int = 6) -> set[tuple[str, ...]]:
    """Extract normalized word n-grams; falls back to full tuple for shorter questions."""
    words = normalize_for_decontam(text).split()
    if not words:
        return set()
    if len(words) < n:
        if len(words) >= short_min_words:
            return {tuple(words)}
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _extract_content_stems(text: str) -> set[str]:
    lowered = text.replace("İ", "i").replace("I", "ı").lower()
    stems: set[str] = set()
    for w in _ALPHA_WORD_RE.findall(lowered):
        if len(w) < 3 or w in _TR_STOPWORDS:
            continue
        stems.add(w[:5] if len(w) >= 5 else w)
    return stems


def extract_number_signature(text: str) -> frozenset[float]:
    """Extract canonical numeric values from Turkish/English math text using answers.py rules."""
    if not text:
        return frozenset()
    cleaned = _TIME_RE.sub(" ", text)
    nums: set[float] = set()

    def _add(val: float | None) -> None:
        if val is not None and math.isfinite(val):
            nums.add(round(float(val), 6))

    # 1. LaTeX fractions
    def _latex_frac_repl(m: re.Match[str]) -> str:
        num = normalize_number(m.group(1))
        den = normalize_number(m.group(2))
        if num is not None and den is not None and den != 0:
            _add(num / den)
        return " "

    cleaned = _LATEX_FRAC_RE.sub(_latex_frac_repl, cleaned)

    # 2. Plain fractions (a/b)
    def _plain_frac_repl(m: re.Match[str]) -> str:
        num = float(m.group(1))
        den = float(m.group(2))
        if den != 0:
            _add(num / den)
        return " "

    cleaned = _PLAIN_FRAC_RE.sub(_plain_frac_repl, cleaned)

    # 3. Remaining numeric tokens (Turkish 12.000 / 0,25 / 1.234,5 and English 12,000 / 0.25)
    for m in _NUM_TOKEN_RE.finditer(cleaned):
        val = normalize_number(m.group(0))
        _add(val)

    return frozenset(nums)


def collect_eval_corpus(
    eval_dir: str | Path,
    *,
    yks_subdir: str = "yks",
) -> tuple[list[dict[str, Any]], dict[str, str], bool]:
    """Collect all JSONL evaluation questions under `eval_dir`, hash every file, and detect YKS."""
    root = Path(eval_dir)
    records: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}
    yks_present = False

    if not root.is_dir():
        return records, file_hashes, False

    jsonl_files = sorted(root.rglob("*.jsonl"))
    for path in jsonl_files:
        rel = path.relative_to(root).as_posix()
        file_hashes[rel] = sha256_file(path)
        if rel.startswith(f"{yks_subdir}/") or rel == yks_subdir:
            yks_present = True
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh):
                line = raw.strip()
                if not line:
                    continue
                row = json.loads(line)
                q = str(row.get("question") or row.get("problem") or row.get("prompt") or "").strip()
                if not q:
                    continue
                records.append(
                    {
                        "id": str(row.get("id", f"{rel}:{line_no}")),
                        "source_file": rel,
                        "question": q,
                        "gold": row.get("gold") if row.get("gold") is not None else row.get("answer"),
                        "answer_type": row.get("answer_type", "expr"),
                    }
                )

    return records, file_hashes, yks_present


def load_aligned_embeddings(
    records: list[dict[str, Any]],
    emb_path: str | Path,
    ids_path: str | Path,
) -> np.ndarray:
    """Load precomputed `.npy` embeddings and strictly align rows to `records` by `id`.

    Raises ValueError on shape/length mismatch or if any record ID is missing (never fills zeros).
    """
    raw_emb = np.load(Path(emb_path))
    if raw_emb.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array in {emb_path}, got shape {raw_emb.shape}")

    ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))
    if not isinstance(ids, list):
        raise ValueError(f"Expected JSON list of IDs in {ids_path}")
    if raw_emb.shape[0] != len(ids):
        raise ValueError(
            f"Embedding rows ({raw_emb.shape[0]}) mismatch IDs length ({len(ids)}) between {emb_path} and {ids_path}"
        )

    id_to_row = {str(rid): i for i, rid in enumerate(ids)}
    missing = [str(r["id"]) for r in records if str(r["id"]) not in id_to_row]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"{len(missing)} record IDs missing from {ids_path} (e.g. {preview}). Refusing to fill zeros."
        )

    row_indices = [id_to_row[str(r["id"])] for r in records]
    return np.asarray(raw_emb[row_indices], dtype=np.float32)


def validate_embedding_args(
    pool_embeddings: str | Path | None,
    pool_embedding_ids: str | Path | None,
    eval_embeddings: str | Path | None,
    eval_embedding_ids: str | Path | None,
) -> bool:
    """Validate semantic embedding CLI arguments: require either ALL four or NONE.

    Returns True if semantic embeddings are enabled (all four provided), False if all None.
    """
    vals = (pool_embeddings, pool_embedding_ids, eval_embeddings, eval_embedding_ids)
    if all(v is None for v in vals):
        return False
    if (pool_embeddings is None) != (pool_embedding_ids is None):
        raise ValueError("Both --pool-embeddings and --pool-embedding-ids must be provided together.")
    if (eval_embeddings is None) != (eval_embedding_ids is None):
        raise ValueError("Both --eval-embeddings and --eval-embedding-ids must be provided together.")
    if pool_embeddings is not None and eval_embeddings is None:
        raise ValueError("--pool-embeddings requires --eval-embeddings and --eval-embedding-ids.")
    if eval_embeddings is not None and pool_embeddings is None:
        raise ValueError("--eval-embeddings requires --pool-embeddings and --pool-embedding-ids.")
    return True


def check_decontamination(
    candidates: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    candidate_embeddings: np.ndarray | None = None,
    eval_embeddings: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Filter candidates against `eval_records` using 13-gram, number-signature, and optional cosine."""
    ngram_size = int(cfg.get("ngram_size", 13))
    short_min_words = int(cfg.get("short_question_min_words", 6))
    min_numbers = int(cfg.get("number_overlap_min_numbers", 3))
    min_num_jaccard = float(cfg.get("number_overlap_min_jaccard", 0.8))
    min_tok_jaccard = float(cfg.get("number_overlap_min_token_jaccard", 0.25))
    cos_threshold = float(cfg.get("semantic_cosine_threshold", 0.92))
    cal_sample_size = int(cfg.get("calibration_sample_size", 30))
    manual_exclude_ids: dict[str, str] = {
        str(k): str(v) for k, v in (cfg.get("manual_exclude_ids") or {}).items()
    }

    # Pre-index eval corpus
    ngram_index: dict[tuple[str, ...], int] = {}
    eval_nums_list: list[frozenset[float]] = []
    eval_stems_list: list[set[str]] = []
    num_inverted: dict[float, list[int]] = defaultdict(list)

    for e_idx, er in enumerate(eval_records):
        q = str(er.get("question", ""))
        for ng in extract_word_ngrams(q, n=ngram_size, short_min_words=short_min_words):
            ngram_index.setdefault(ng, e_idx)
        nums = extract_number_signature(q)
        eval_nums_list.append(nums)
        eval_stems_list.append(_extract_content_stems(q))
        if len(nums) >= min_numbers:
            for val in nums:
                num_inverted[val].append(e_idx)

    # Optional precomputed cosine similarity (computed in batches to stay memory-safe)
    best_cos_scores: np.ndarray | None = None
    best_cos_eval_idx: np.ndarray | None = None
    if candidate_embeddings is not None and eval_embeddings is not None and len(candidates) > 0 and len(eval_records) > 0:
        c_arr = np.asarray(candidate_embeddings, dtype=np.float32)
        e_arr = np.asarray(eval_embeddings, dtype=np.float32)
        if c_arr.shape[0] != len(candidates):
            raise ValueError(f"candidate_embeddings rows ({c_arr.shape[0]}) != len(candidates) ({len(candidates)})")
        if e_arr.shape[0] != len(eval_records):
            raise ValueError(f"eval_embeddings rows ({e_arr.shape[0]}) != len(eval_records) ({len(eval_records)})")
        c_norm = c_arr / np.maximum(np.linalg.norm(c_arr, axis=1, keepdims=True), 1e-12)
        e_norm = e_arr / np.maximum(np.linalg.norm(e_arr, axis=1, keepdims=True), 1e-12)
        best_cos_scores = np.empty(len(candidates), dtype=np.float32)
        best_cos_eval_idx = np.empty(len(candidates), dtype=np.int64)
        batch_size = 2048
        for start in range(0, len(candidates), batch_size):
            end = min(start + batch_size, len(candidates))
            sims = c_norm[start:end] @ e_norm.T
            idx = np.argmax(sims, axis=1)
            best_cos_eval_idx[start:end] = idx
            best_cos_scores[start:end] = sims[np.arange(end - start), idx]

    clean: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    counts = {
        "flagged_total": 0,
        "flagged_ngram": 0,
        "flagged_number_signature": 0,
        "flagged_semantic": 0,
        "flagged_manual_review": 0,
    }
    boundary_pairs: list[dict[str, Any]] = []

    for c_idx, cand in enumerate(candidates):
        q = str(cand.get("question", ""))
        cand_id = str(cand.get("id") or "")
        reason: str | None = None
        matched_eval: dict[str, Any] | None = None
        manual_eval_id: str | None = None
        score: float | None = None

        # 0. Explicit manual review exclusions (from config decontam.manual_exclude_ids)
        if cand_id in manual_exclude_ids:
            reason = "manual_review"
            manual_eval_id = manual_exclude_ids[cand_id]
            score = 1.0

        # 1. Exact 13-gram overlap (sorted for PYTHONHASHSEED determinism)
        if reason is None:
            for ng in sorted(extract_word_ngrams(q, n=ngram_size, short_min_words=short_min_words)):
                hit_idx = ngram_index.get(ng)
                if hit_idx is not None:
                    reason = "ngram_13"
                    matched_eval = eval_records[hit_idx]
                    score = 1.0
                    break

        # 2. Turkish-normalized number-signature overlap + lexical/gold check
        if reason is None:
            c_nums = extract_number_signature(q)
            if len(c_nums) >= min_numbers:
                overlap_counts: dict[int, int] = defaultdict(int)
                for val in sorted(c_nums):
                    for e_idx in num_inverted.get(val, ()):
                        overlap_counts[e_idx] += 1
                min_shared = max(min_numbers - 1, math.ceil(min_num_jaccard * min_numbers))
                c_stems: set[str] | None = None
                for e_idx, shared in sorted(overlap_counts.items()):
                    if shared < min_shared:
                        continue
                    e_nums = eval_nums_list[e_idx]
                    num_jacc = shared / len(c_nums | e_nums)
                    if num_jacc < min_num_jaccard:
                        continue
                    if c_stems is None:
                        c_stems = _extract_content_stems(q)
                    e_stems = eval_stems_list[e_idx]
                    union_stems = c_stems | e_stems
                    tok_jacc = (len(c_stems & e_stems) / len(union_stems)) if union_stems else 0.0
                    # Flag if lexical overlap meets threshold (catches paraphrased/reworded eval questions)
                    if tok_jacc >= min_tok_jaccard:
                        reason = "number_signature"
                        matched_eval = eval_records[e_idx]
                        score = round(num_jacc, 4)
                        break
                    # Or if both share ≥4 identical numbers AND exact same gold answer + at least 1 shared stem
                    er = eval_records[e_idx]
                    if (
                        shared >= 4
                        and len(c_stems & e_stems) >= 1
                        and cand.get("gold") is not None
                        and er.get("gold") is not None
                        and answers_equal(str(cand["gold"]), str(er["gold"]), answer_type="expr")
                    ):
                        reason = "number_signature"
                        matched_eval = er
                        score = round(num_jacc, 4)
                        break

        # 3. Precomputed semantic cosine similarity
        if best_cos_scores is not None and best_cos_eval_idx is not None:
            cos_val = float(best_cos_scores[c_idx])
            e_idx = int(best_cos_eval_idx[c_idx])
            if reason is None and cos_val >= cos_threshold:
                reason = "semantic_cosine"
                matched_eval = eval_records[e_idx]
                score = round(cos_val, 5)
            elif cos_threshold - 0.05 <= cos_val < cos_threshold + 0.05 and len(boundary_pairs) < cal_sample_size * 4:
                boundary_pairs.append(
                    {
                        "candidate_id": cand.get("id"),
                        "eval_id": eval_records[e_idx].get("id"),
                        "eval_file": eval_records[e_idx].get("source_file"),
                        "cosine": round(cos_val, 5),
                    }
                )

        if reason is not None:
            flagged_item = dict(cand)
            flagged_item["decontam_reason"] = reason
            flagged_item["decontam_eval_id"] = (
                manual_eval_id
                if reason == "manual_review"
                else (matched_eval.get("id") if matched_eval else None)
            )
            flagged_item["decontam_eval_file"] = matched_eval.get("source_file") if matched_eval else None
            flagged_item["decontam_score"] = score
            flagged.append(flagged_item)
            counts["flagged_total"] += 1
            if reason == "ngram_13":
                counts["flagged_ngram"] += 1
            elif reason == "number_signature":
                counts["flagged_number_signature"] += 1
            elif reason == "semantic_cosine":
                counts["flagged_semantic"] += 1
            elif reason == "manual_review":
                counts["flagged_manual_review"] += 1
        else:
            clean.append(cand)

    boundary_pairs.sort(key=lambda x: abs(x["cosine"] - cos_threshold))
    counts["calibration_boundary_pairs"] = boundary_pairs[:cal_sample_size]
    return clean, flagged, counts
