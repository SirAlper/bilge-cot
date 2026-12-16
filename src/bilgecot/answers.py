"""Turkish-aware answer extraction, number normalization, and equivalence checking.

Priority order for extraction (Faz 1.1):
1. \\boxed{...} (last occurrence, preferring after </think>)
2. Explicit answer marker lines: Cevap:, Sonuç:, Yanıt:, Doğru cevap:, ####
3. Last valid answer after </think>
4. Last valid answer in the full text
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)

_UNITS_RE = re.compile(
    r"(?i)\b("
    r"tl|türk\s+lirası|lira|kuruş|kr|"
    r"kilometre|km|metre|m|santimetre|cm|milimetre|mm|"
    r"kilogram|kg|gram|gr|g|ton|miligram|mg|"
    r"litre|lt|ml|"
    r"adet|tane|kişi|öğrenci|kalem|kitap|elma|para|madeni\s+para|"
    r"gün|saat|dakika|dk|saniye|sn|hafta|ay|yıl|yaş|puan|derece"
    r")\.?\b"
)

_ONES: dict[str, int] = {
    "sıfır": 0,
    "bir": 1,
    "iki": 2,
    "üç": 3,
    "dört": 4,
    "beş": 5,
    "altı": 6,
    "yedi": 7,
    "sekiz": 8,
    "dokuz": 9,
}

_TENS: dict[str, int] = {
    "on": 10,
    "yirmi": 20,
    "otuz": 30,
    "kırk": 40,
    "elli": 50,
    "altmış": 60,
    "yetmiş": 70,
    "seksen": 80,
    "doksan": 90,
}

_LOCATIVE_DENOMS: dict[str, int] = {
    "ikide": 2,
    "üçte": 3,
    "dörtte": 4,
    "beşte": 5,
    "altıda": 6,
    "yedide": 7,
    "sekizde": 8,
    "dokuzda": 9,
    "onda": 10,
    "yirmide": 20,
    "yüzde": 100,
}

_FRAC_LATEX_RE = re.compile(r"^\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}$")
_TIME_STRICT_RE = re.compile(r"^\s*(\d{1,2})[:.](\d{2})\s*$")
_TIME_COLON_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
_SPACED_THOUSANDS_RE = re.compile(r"^-?\d{1,3}(?:\s+\d{3})+(?:[.,]\d+)?$")
_TR_DOT_THOUSANDS_RE = re.compile(r"^-?[1-9]\d{0,2}(?:\.\d{3})+$")
_EN_COMMA_THOUSANDS_RE = re.compile(r"^-?[1-9]\d{0,2}(?:,\d{3})+$")


def _turkish_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def _parse_tr_integer_words(tokens: list[str]) -> int | None:
    if not tokens:
        return None
    total = 0
    current = 0
    matched_any = False
    for tok in tokens:
        if tok in _ONES:
            current += _ONES[tok]
            matched_any = True
        elif tok in _TENS:
            current += _TENS[tok]
            matched_any = True
        elif tok == "yüz":
            current = (current if current > 0 else 1) * 100
            matched_any = True
        elif tok == "bin":
            total += (current if current > 0 else 1) * 1000
            current = 0
            matched_any = True
        elif tok == "milyon":
            total += (current if current > 0 else 1) * 1_000_000
            current = 0
            matched_any = True
        else:
            return None
    if not matched_any:
        return None
    return total + current


def parse_turkish_words_number(text: str) -> float | None:
    """Parse common Turkish number and fraction phrases into floats."""
    cleaned = _turkish_lower(text).strip()
    cleaned = re.sub(r"[.,!?;:]+$", "", cleaned).strip()
    if not cleaned:
        return None

    if cleaned == "yarım":
        return 0.5
    if cleaned == "çeyrek":
        return 0.25

    tokens = cleaned.split()

    # "<int> buçuk" (e.g. "üç buçuk" -> 3.5)
    if len(tokens) >= 2 and tokens[-1] == "buçuk":
        base = _parse_tr_integer_words(tokens[:-1])
        if base is not None:
            return float(base) + 0.5

    # "<denom-locative> <num>" (e.g. "üçte bir" -> 1/3, "beşte iki" -> 2/5)
    if len(tokens) >= 2 and tokens[0] in _LOCATIVE_DENOMS:
        denom = _LOCATIVE_DENOMS[tokens[0]]
        num_tokens = tokens[1:]
        # strip possessive suffix on last token: biri->bir, ikisi->iki, üçü->üç
        suffix_map = {
            "biri": "bir",
            "ikisi": "iki",
            "üçü": "üç",
            "dördü": "dört",
            "beşi": "beş",
            "altısı": "altı",
            "yedisi": "yedi",
            "sekizi": "sekiz",
            "dokuzu": "dokuz",
        }
        num_tokens = [suffix_map.get(t, t) for t in num_tokens]
        num = _parse_tr_integer_words(num_tokens)
        if num is not None:
            return float(num) / float(denom)

    # Pure Turkish integer words (e.g. "elli beş" -> 55)
    int_val = _parse_tr_integer_words(tokens)
    if int_val is not None:
        return float(int_val)

    return None


def _strip_latex_wrappers(raw: str) -> str:
    s = raw.strip()
    s = s.replace("\\$", "$").replace("\\%", "%")
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\text\{([^{}]*)\}$", r"\1", s).strip()
    return s


def normalize_number(raw: str, *, answer_type: str | None = None) -> float | None:
    """Normalize a Turkish or standard numeric string to a float.

    Returns None for time strings (09:15), algebraic variables (3x), or unparseable text.
    """
    if not raw or not isinstance(raw, str):
        return None

    s = _strip_latex_wrappers(raw)
    if not s:
        return None

    # Reject time formats with colon like 09:15
    if ":" in s:
        return None

    # Track currency/percent markers before stripping
    had_dollar = "$" in raw
    had_percent = "%" in s
    s = s.replace("₺", "").replace("$", "").replace("€", "").replace("%", "").strip()

    # Strip trailing punctuation (except decimal/fraction symbols)
    s = re.sub(r"[.;,!?'\"()]+$", "", s).strip()
    s = re.sub(r"^[(\s]+", "", s).strip()

    # Strip known Turkish units (only whole words)
    s_no_units = _UNITS_RE.sub("", s).strip()
    if s_no_units:
        s = s_no_units

    # Strip trailing apostrophe suffixes like "29'dur" -> "29"
    s = re.sub(r"['’][a-zA-ZçğıöşüÇĞİÖŞÜ]+$", "", s).strip()

    if not s:
        return None

    # Try Turkish word numbers first if no digits
    if not any(ch.isdigit() for ch in s):
        word_val = parse_turkish_words_number(s)
        if word_val is not None:
            return word_val / 100.0 if (had_percent and answer_type == "ratio") else word_val
        return None

    # Reject expressions containing letters (e.g. "3x", "2x + 5") except LaTeX \frac
    if not _FRAC_LATEX_RE.match(s):
        if re.search(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]", s):
            return None

    # Handle LaTeX \frac{a}{b}
    frac_m = _FRAC_LATEX_RE.match(s)
    if frac_m:
        num = normalize_number(frac_m.group(1))
        den = normalize_number(frac_m.group(2))
        if num is not None and den is not None and den != 0:
            val = num / den
            return val / 100.0 if (had_percent and answer_type == "ratio") else val
        return None

    # Handle plain fraction a/b
    if "/" in s and s.count("/") == 1:
        left, right = s.split("/", 1)
        num = normalize_number(left)
        den = normalize_number(right)
        if num is not None and den is not None and den != 0:
            val = num / den
            return val / 100.0 if (had_percent and answer_type == "ratio") else val
        return None

    # Normalize Unicode minus
    s = s.replace("−", "-").replace("–", "-").strip()

    # Handle spaced thousands like "24 000" or "24 000,5"
    if _SPACED_THOUSANDS_RE.match(s):
        s = re.sub(r"\s+", "", s)
    elif " " in s:
        # Other internal spaces (not spaced thousands) -> not a single clean number
        return None

    # Disambiguate '.' and ','
    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            # Turkish: 1.234,5 -> 1234.5
            s = s.replace(".", "").replace(",", ".")
        else:
            # English: 1,200.5 -> 1200.5
            s = s.replace(",", "")
    elif "," in s:
        if had_dollar and _EN_COMMA_THOUSANDS_RE.match(s):
            s = s.replace(",", "")
        elif s.count(",") > 1 and _EN_COMMA_THOUSANDS_RE.match(s):
            s = s.replace(",", "")
        else:
            # Turkish decimal: 0,25 -> 0.25
            s = s.replace(",", ".")
    elif "." in s:
        if _TR_DOT_THOUSANDS_RE.match(s):
            # Turkish thousands: 12.000 -> 12000
            s = s.replace(".", "")

    try:
        val = float(s)
    except ValueError:
        return None

    if not math.isfinite(val):
        return None

    if had_percent and answer_type == "ratio":
        return val / 100.0
    return val


def _extract_all_boxed(text: str) -> list[str]:
    """Extract contents of all \\boxed{...} spans, supporting nested braces."""
    results: list[str] = []
    marker = "\\boxed{"
    idx = 0
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        cur = start
        while cur < len(text) and depth > 0:
            ch = text[cur]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cur += 1
        if depth == 0:
            results.append(text[start : cur - 1].strip())
            idx = cur
        else:
            break
    return results


def _split_post_think(text: str) -> str:
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return text


def _extract_choice_from_segment(segment: str) -> str | None:
    stripped = segment.strip()
    m_exact = re.fullmatch(r"\(?([a-eA-E])\)?\.?", stripped)
    if m_exact:
        return m_exact.group(1).upper()

    # Explicit marker with choice letter
    m_list = list(
        re.finditer(
            r"(?i)(?:doğru\s+cevap|cevap|sonuç|yanıt|seçenek|şık)\s*[:\-]?\s*\(?([A-E])\)?(?:\s*şıkkı|\s*seçeneği|\b)",
            segment,
        )
    )
    if m_list:
        return m_list[-1].group(1).upper()

    m_sik = list(re.finditer(r"(?i)\(?([A-E])\)?\s*(?:şıkkı|seçeneği)", segment))
    if m_sik:
        return m_sik[-1].group(1).upper()

    # Standalone single letter at end
    m_end = list(re.finditer(r"(?:^|[\s:(])([A-E])(?=[)\s.,!?;:]|$)", segment))
    if m_end:
        return m_end[-1].group(1).upper()
    return None


def _extract_time_from_segment(segment: str) -> str | None:
    matches = list(re.finditer(r"\b(\d{1,2}[:.]\d{2})\b", segment))
    if matches:
        return matches[-1].group(1)
    return None


def _find_number_candidates(segment: str) -> list[str]:
    # Mask time formats (09:15) and algebraic variables (3x, 2y) so they are not picked up
    masked = _TIME_COLON_RE.sub(" __TIME__ ", segment)
    masked = re.sub(r"\b-?\d+(?:[.,]\d+)?[a-zA-ZçğıöşüÇĞİÖŞÜ]\b", " __VAR__ ", masked)

    # Match LaTeX fractions, spaced thousands, Turkish/standard numbers, plain fractions, %numbers
    pattern = re.compile(
        r"\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\}"
        r"|%?-?\d{1,3}(?:\s+\d{3})+(?:[.,]\d+)?"
        r"|%?-?\d+(?:[.,]\d+)*(?:/\d+(?:[.,]\d+)*)?%?"
    )
    return [m.group(0).strip() for m in pattern.finditer(masked)]


def _extract_last_number_str(segment: str) -> str | None:
    for cand in reversed(_find_number_candidates(segment)):
        if normalize_number(cand) is not None:
            return cand
    return None


def _extract_first_number_str(segment: str) -> str | None:
    for cand in _find_number_candidates(segment):
        if normalize_number(cand) is not None:
            return cand
    return None


def _extract_number_from_marker(marker: str, *, answer_type: str | None = None) -> str:
    """Resolve a marker line when it isn't a standalone number.

    Priority:
    1. If '=' is present: number after the last '=' (before '(' if present).
    2. Else if '(' is present: number before the first '('.
    3. Else: first valid number on the line.
    """
    if normalize_number(marker, answer_type=answer_type) is not None:
        return marker

    if "=" in marker:
        rhs = marker.rsplit("=", 1)[1].strip()
        if normalize_number(rhs, answer_type=answer_type) is not None:
            return rhs
        if "(" in rhs:
            before_paren = rhs.split("(", 1)[0].strip()
            num = _extract_first_number_str(before_paren)
            if num is not None:
                return num
        num = _extract_first_number_str(rhs)
        if num is not None:
            return num

    if "(" in marker:
        before_paren = marker.split("(", 1)[0].strip()
        num = _extract_first_number_str(before_paren)
        if num is not None:
            return num

    first_num = _extract_first_number_str(marker)
    if first_num is not None:
        return first_num
    return marker


def _extract_marker_line(segment: str) -> str | None:
    # Check #### <ans> or Cevap: / Sonuç: / Yanıt: / Doğru cevap:
    marker_re = re.compile(
        r"(?im)(?:^|\n)\s*(?:####|(?:doğru\s+)?(?:cevap|sonuç|yanıt)\s*[:\-])\s*(.+)$"
    )
    matches = list(marker_re.finditer(segment))
    if not matches:
        # Also allow inline "Cevap: X" if not at start of line
        inline_re = re.compile(
            r"(?i)(?:doğru\s+cevap|cevap|sonuç|yanıt)\s*[:\-]\s*([^\n]+)"
        )
        matches = list(inline_re.finditer(segment))
    if not matches:
        return None
    val = matches[-1].group(1).strip()
    # Clean trailing sentence period if it's not part of a time/decimal
    val = re.sub(r"[.!?]+$", "", val).strip()
    return val or None


def extract_answer(text: str, *, answer_type: str | None = None) -> str | None:
    """Extract the final predicted answer from a model completion."""
    if not text or not isinstance(text, str):
        return None

    post_think = _split_post_think(text)

    # 1. \boxed{...} — prefer post-</think>, fallback to full text
    boxed_post = _extract_all_boxed(post_think)
    if boxed_post:
        ans = boxed_post[-1]
        if answer_type == "choice":
            ch = _extract_choice_from_segment(ans)
            return ch or ans
        return ans
    boxed_all = _extract_all_boxed(text)
    if boxed_all:
        ans = boxed_all[-1]
        if answer_type == "choice":
            ch = _extract_choice_from_segment(ans)
            return ch or ans
        return ans

    # Special handling for choice
    if answer_type == "choice":
        for seg in (post_think, text):
            marker = _extract_marker_line(seg)
            if marker:
                ch = _extract_choice_from_segment(marker)
                if ch:
                    return ch
            ch = _extract_choice_from_segment(seg)
            if ch:
                return ch
        return None

    # Special handling for time
    if answer_type == "time":
        for seg in (post_think, text):
            marker = _extract_marker_line(seg)
            if marker:
                t = _extract_time_from_segment(marker)
                if t:
                    return t
            t = _extract_time_from_segment(seg)
            if t:
                return t
        return None

    # 2. Marker line (Cevap:, Sonuç:, Yanıt:, ####) — prefer post-</think>
    for seg in (post_think, text):
        marker = _extract_marker_line(seg)
        if marker:
            if answer_type != "expr":
                return _extract_number_from_marker(marker, answer_type=answer_type)
            return marker

    # 3. Last number after </think>
    if "</think>" in text:
        num = _extract_last_number_str(post_think)
        if num is not None:
            return num

    # 4. Last number in full text
    return _extract_last_number_str(text)


def _normalize_time(val: str) -> tuple[int, int] | None:
    s = _strip_latex_wrappers(val)
    m = _TIME_STRICT_RE.match(s)
    if not m:
        m_in = re.search(r"\b(\d{1,2})[:.](\d{2})\b", s)
        if not m_in:
            return None
        m = m_in
    h, mn = int(m.group(1)), int(m.group(2))
    if 0 <= h <= 24 and 0 <= mn <= 59:
        return (h, mn)
    return None


def _latex_to_sympy_str(expr: str) -> str:
    s = _strip_latex_wrappers(expr)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\pi", "pi")
    s = s.replace("−", "-")
    # Iteratively replace \frac{a}{b} -> ((a)/(b)) and \sqrt{a} -> sqrt(a)
    for _ in range(5):
        new_s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        new_s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", new_s)
        if new_s == s:
            break
        s = new_s
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    return s.strip()


def _parse_sympy_expr(expr: str) -> Any | None:
    s = _latex_to_sympy_str(expr)
    if not s:
        return None
    # Handle tuples / coordinates like (3, pi/2)
    if s.startswith("(") and s.endswith(")") and "," in s:
        inner = s[1:-1]
        parts = [p.strip() for p in inner.split(",")]
        parsed = []
        for p in parts:
            try:
                parsed.append(parse_expr(p, transformations=_SYMPY_TRANSFORMS))
            except Exception:
                return None
        return tuple(parsed)
    try:
        return parse_expr(s, transformations=_SYMPY_TRANSFORMS)
    except Exception:
        return None


def _sympy_equal(pred: str, gold: str) -> bool:
    e1 = _parse_sympy_expr(pred)
    e2 = _parse_sympy_expr(gold)
    if e1 is None or e2 is None:
        return False
    if isinstance(e1, tuple) and isinstance(e2, tuple):
        if len(e1) != len(e2):
            return False
        return all(sp.simplify(a - b) == 0 for a, b in zip(e1, e2, strict=True))
    if isinstance(e1, tuple) or isinstance(e2, tuple):
        return False
    try:
        return bool(sp.simplify(e1 - e2) == 0)
    except Exception:
        return False


def _try_exact_fraction(raw: str) -> Fraction | None:
    s = _strip_latex_wrappers(raw).strip()
    m = _FRAC_LATEX_RE.match(s)
    if m:
        s = f"{m.group(1).strip()}/{m.group(2).strip()}"
    if "/" in s and s.count("/") == 1:
        a, b = s.split("/", 1)
        try:
            return Fraction(int(a.strip()), int(b.strip()))
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _wrap_latex_dollar(s: str) -> str:
    stripped = s.strip()
    if stripped.startswith("$") and stripped.endswith("$"):
        return stripped
    return f"${stripped}$"


def _math_verify_equal(pred: str, gold: str) -> bool:
    """Use `math-verify` for symbolic/LaTeX equivalence (falls back cleanly if unavailable)."""
    try:
        from math_verify import parse, verify
    except Exception:
        return False

    try:
        # Pass 1: raw text (handles units like "9 cm^2" -> 9 and "x = 5" -> 5)
        g_raw = parse(gold)
        p_raw = parse(pred)
        if g_raw and p_raw and verify(g_raw, p_raw):
            return True

        # Pass 2: $-wrapped LaTeX (handles \sqrt{117} == 3\sqrt{13}, \frac, \pi, tuples)
        g_tex = parse(_wrap_latex_dollar(gold))
        p_tex = parse(_wrap_latex_dollar(pred))
        if g_tex and p_tex and verify(g_tex, p_tex):
            return True
    except Exception:
        return False
    return False


def answers_equal(
    pred: str | None,
    gold: str | None,
    *,
    answer_type: str | None = None,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> bool:
    """Compare a predicted answer with the gold answer."""
    if pred is None or gold is None:
        return False

    pred_s = str(pred).strip()
    gold_s = str(gold).strip()
    if not pred_s or not gold_s:
        return False

    # 1. Choice comparison
    if answer_type == "choice":
        p_ch = _extract_choice_from_segment(pred_s)
        g_ch = _extract_choice_from_segment(gold_s)
        return p_ch is not None and g_ch is not None and p_ch == g_ch

    # 2. Time comparison
    if answer_type == "time":
        p_t = _normalize_time(pred_s)
        g_t = _normalize_time(gold_s)
        return p_t is not None and g_t is not None and p_t == g_t

    # 2B. Symbolic / LaTeX expressions: prefer math-verify, fallback to rules below
    if answer_type == "expr" and _math_verify_equal(pred_s, gold_s):
        return True

    # 3. Exact fraction check when both are integer fractions
    p_frac = _try_exact_fraction(pred_s)
    g_frac = _try_exact_fraction(gold_s)
    if p_frac is not None and g_frac is not None:
        return p_frac == g_frac

    # 4. Numeric comparison
    p_num = normalize_number(pred_s, answer_type=answer_type)
    g_num = normalize_number(gold_s, answer_type=answer_type)
    if p_num is not None and g_num is not None:
        return math.isclose(p_num, g_num, rel_tol=rel_tol, abs_tol=abs_tol)

    # 5. SymPy algebraic / LaTeX expression comparison
    if _sympy_equal(pred_s, gold_s):
        return True

    # 6. Case-insensitive normalized string fallback
    return _turkish_lower(_strip_latex_wrappers(pred_s)) == _turkish_lower(
        _strip_latex_wrappers(gold_s)
    )
