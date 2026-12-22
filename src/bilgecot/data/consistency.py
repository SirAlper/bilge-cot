"""Three-state reasoning vs final-answer consistency check (Faz 4).

States:
- "consistent"    : normalized final answer appears in the tail window of reasoning,
                    OR the last valid explicit marked answer matches via `compare_answers`.
- "contradiction" : ONLY when a valid explicit marked answer AND `final_extracted` are BOTH
                    parseable as number/expression (or choice letter when `answer_type == "choice"`)
                    AND `compare_answers` returns `False`.
- "unknown"       : everything else (never treats prose, "cevabı ...", or unmarked free numbers as answers).
"""

from __future__ import annotations

import re
from typing import Any

from bilgecot.answers import (
    _extract_all_boxed,
    _math_verify_equal,
    _parse_physical_with_meta,
    _strip_latex_wrappers,
    compare_answers,
    normalize_number,
)

# Strictly: "nihai cevap" / "cevap" / "sonuç" + optional ':' or '=' + rest of line (NO "cevabı"!)
_EXPLICIT_MARKER_RE = re.compile(
    r"(?i)\b(?:nihai\s+cevap|cevap|sonuç)\s*[:=]?\s*([^\n]+)"
)
_TR_COPULA_SUFFIX_RE = re.compile(
    r"(?i)(?:['’](?:d[iıuü]r|t[iıuü]r)|(?:\s+(?:olur|bulunur|eder|olarak\s+bulunur|eşit(?:tir)?)))\s*$"
)
_CHOICE_LETTER_RE = re.compile(r"^\(?([A-Ea-e])\)?$")
_HAS_MATH_OR_DIGIT_RE = re.compile(r"[\d\\$]")
_PROSE_START_RE = re.compile(r"^(?:[A-Za-zÇĞİÖŞÜçğıöşü]{2,})\b")
_VAR_ASSIGN_RE = re.compile(r"^[A-Za-z\\][A-Za-z0-9_{}]*\s*=\s*(.+)$")


def _clean_candidate(raw: str) -> str:
    s = raw.strip()
    # Unwrap trailing sentence punctuation without breaking decimal points or commas inside numbers
    s = re.sub(r"\s*[;!?]+\s*$", "", s).strip()
    # Strip trailing Turkish copula suffix (e.g. "15.1 N'dir." -> "15.1 N")
    s = s.rstrip(".").strip()
    s = _TR_COPULA_SUFFIX_RE.sub("", s).strip()
    s = s.rstrip(".").strip()
    # Strip surrounding markdown bold **...**
    s = s.strip("*").strip()
    return s


def _is_valid_explicit_value(cand: str, *, answer_type: str | None = None) -> bool:
    """Return True iff `cand` starts with a number/LaTeX math, var=number, or (for choice) single letter."""
    s = _clean_candidate(cand)
    if not s or s in {"...", "…"}:
        return False

    # Strip wrapping $...$ or \(...\) for start inspection
    s_check = s
    if s_check.startswith("$") and s_check.endswith("$") and len(s_check) > 2:
        s_check = s_check[1:-1].strip()
    elif s_check.startswith(r"\(") and s_check.endswith(r"\)") and len(s_check) > 4:
        s_check = s_check[2:-2].strip()
    if not s_check or s_check in {"...", "…"}:
        return False

    # Choice letter allowed ONLY when answer_type == "choice"
    if (answer_type or "").strip().lower() == "choice" and _CHOICE_LETTER_RE.match(s_check):
        return True

    # Allow short variable assignment like "CF = 15" when RHS starts with number/LaTeX
    m_var = _VAR_ASSIGN_RE.match(s_check)
    if m_var:
        rhs = m_var.group(1).strip()
        if rhs and (rhs[0].isdigit() or rhs[0] in "-+\\$.("):
            return True

    # Must contain a digit or LaTeX command and NOT start with a plain 2+ letter prose word
    if not _HAS_MATH_OR_DIGIT_RE.search(s_check):
        return False
    if _PROSE_START_RE.match(s_check):
        return False
    # Reject bare leading comma/punct garbage
    if not (s_check[0].isdigit() or s_check[0] in "-+\\$.("):
        return False
    return True


def _is_parseable_answer(raw: str, *, answer_type: str | None = None) -> bool:
    """Return True iff `raw` parses as a number, physical quantity, math expr, or valid choice."""
    s = _clean_candidate(raw)
    if not s:
        return False
    atype = (answer_type or "expr").strip().lower()
    if atype == "choice":
        return bool(_CHOICE_LETTER_RE.match(_strip_latex_wrappers(s).strip()))
    if normalize_number(s) is not None:
        return True
    if _parse_physical_with_meta(s, number_locale="en") is not None:
        return True
    if _parse_physical_with_meta(s, number_locale="tr") is not None:
        return True
    if _HAS_MATH_OR_DIGIT_RE.search(s):
        # Verify math-verify can genuinely parse it (not plain prose)
        mv = _math_verify_equal(s, s)
        if mv is True:
            return True
    return False


def _extract_last_explicit_think_answer(
    tail: str,
    *,
    answer_type: str | None = None,
) -> str | None:
    """Extract only the last valid explicitly marked answer from `tail`."""
    candidates: list[tuple[int, str]] = []

    # (a) All \boxed{...} spans (skip empty, "...", or plain prose-only)
    search_idx = 0
    for content in _extract_all_boxed(tail):
        pos = tail.find("\\boxed{" + content, search_idx)
        if pos == -1:
            pos = tail.rfind("\\boxed{")
        search_idx = max(search_idx, pos + 7)
        cleaned = _clean_candidate(content)
        if _is_valid_explicit_value(cleaned, answer_type=answer_type):
            candidates.append((pos, cleaned))

    # (b) "nihai cevap" / "cevap" / "sonuç" + optional ':' or '=' + immediate valid value
    for m in _EXPLICIT_MARKER_RE.finditer(tail):
        raw_rest = m.group(1).strip()
        if not raw_rest:
            continue
        # If the marker directly introduces a \boxed{...}, unwrap it (also captured in (a))
        inner_b = _extract_all_boxed(raw_rest)
        if inner_b and raw_rest.lstrip().startswith(r"\boxed{"):
            val = _clean_candidate(inner_b[0])
            if _is_valid_explicit_value(val, answer_type=answer_type):
                candidates.append((m.start(), val))
            continue
        # Trim trailing explanatory clause separated by ";", "!", "?", " - ", or "\n"
        val_raw = re.split(r"\s+(?:—|–)\s+|[;!?]", raw_rest, maxsplit=1)[0]
        # Strip trailing Turkish explanatory sentence after ". " ONLY if followed by an uppercase letter
        # (never splits decimal points like "7.32 N" or commas like "6,30 × 10^3 V"!)
        val_raw = re.split(r"\.\s+(?=[A-ZÇĞİÖŞÜ])", val_raw, maxsplit=1)[0]
        val = _clean_candidate(val_raw)
        if _is_valid_explicit_value(val, answer_type=answer_type):
            # If value is "CF = 15", keep right-hand side for cleaner comparison
            m_var = _VAR_ASSIGN_RE.match(val)
            if m_var:
                val = _clean_candidate(m_var.group(1))
            candidates.append((m.start(), val))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _normalized_final_appears_in_tail(tail: str, final_extracted: str) -> bool:
    """Boundary-aware check for whether normalized `final_extracted` appears in `tail`."""
    target = _strip_latex_wrappers(str(final_extracted)).strip()
    if not target:
        return False

    # Normalize multiplication / LaTeX spacing differences so "8.75 × 10^{6} V/m" matches "8.75 \times 10^{6} \, \text{V/m}"
    def _compact(x: str) -> str:
        s = re.sub(r"\\(?:text|mathrm|textbf|textit)\{([^{}]*)\}", r"\1", x)
        s = s.replace("\\times", "x").replace("×", "x").replace("\\cdot", "*").replace("⋅", "*")
        s = re.sub(r"\\[,;! ]|\$|\\left|\\right", "", s)
        s = re.sub(r"\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\s+", "", s)
        return s.lower()

    # 1. Exact boundary-aware normalized text match
    pat = re.compile(
        r"(?<![A-Za-z0-9_.])" + re.escape(target) + r"(?![A-Za-z0-9_.])",
        flags=re.IGNORECASE,
    )
    if pat.search(tail):
        return True

    # 2. Compact math/unit match (only when target has >=2 compact chars to avoid single-digit false match)
    t_comp = _compact(target)
    if len(t_comp) >= 2 and any(ch.isdigit() for ch in t_comp):
        tail_comp = _compact(tail)
        if t_comp in tail_comp:
            # Verify digit boundary on both sides inside tail_comp
            pat_c = re.compile(r"(?<!\d)" + re.escape(t_comp) + r"(?!\d)")
            if pat_c.search(tail_comp):
                return True

    # 3. Numeric canonical match (handles "15" vs "15.0" or "12.000" vs "12000")
    t_num = normalize_number(target)
    if t_num is not None:
        int_target = str(int(t_num)) if float(t_num).is_integer() else None
        if int_target and int_target != target:
            pat_int = re.compile(
                r"(?<![A-Za-z0-9_.])" + re.escape(int_target) + r"(?![A-Za-z0-9_.])"
            )
            if pat_int.search(tail):
                return True
    return False


def check_consistency(
    reasoning: str,
    final_extracted: str | None,
    *,
    answer_type: str | None = None,
    source: str | None = None,
    rel_tol: float | None = 0.01,
    tail_chars: int = 1500,
) -> dict[str, Any]:
    """Classify `(reasoning, final_extracted)` as `consistent`, `unknown`, or `contradiction`."""
    if not reasoning or final_extracted is None or not str(final_extracted).strip():
        return {"status": "unknown", "explicit_think_answer": None}

    tail = reasoning[-tail_chars:] if tail_chars > 0 else reasoning
    final_s = str(final_extracted).strip()

    explicit_ans = _extract_last_explicit_think_answer(tail, answer_type=answer_type)

    # 1. Direct normalized occurrence in tail window -> consistent
    if _normalized_final_appears_in_tail(tail, final_s):
        return {"status": "consistent", "explicit_think_answer": explicit_ans}

    # 2. Explicit marked answer in tail -> compare strictly via compare_answers
    if explicit_ans is not None:
        if compare_answers(
            explicit_ans,
            final_s,
            answer_type=answer_type,
            source=source,
            rel_tol=rel_tol,
        ):
            return {"status": "consistent", "explicit_think_answer": explicit_ans}
        # contradiction ONLY when BOTH sides parse as valid number/expression (or choice)
        if _is_parseable_answer(explicit_ans, answer_type=answer_type) and _is_parseable_answer(
            final_s, answer_type=answer_type
        ):
            return {"status": "contradiction", "explicit_think_answer": explicit_ans}
        return {"status": "unknown", "explicit_think_answer": explicit_ans}

    # 3. Unmarked ending -> unknown (never treat arbitrary last number as answer)
    return {"status": "unknown", "explicit_think_answer": None}
