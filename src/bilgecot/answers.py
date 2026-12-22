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
_GROUPED_THOUSANDS_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(-?\d{1,3}(?:\.\d{3})+(?:,\d+)?|-?\d{1,3}(?:,\d{3})+(?:\.\d+)?)(?![A-Za-z0-9_.,])"
)
_CHAINED_DOT_NUM_RE = re.compile(r"\d+\.\d+\.\d+")
_LEADING_DOT_NUM_RE = re.compile(r"(?:^|[^0-9])\.[0-9]+")
_GENUINE_ZERO_OP_RE = re.compile(r"[+\-*/^]|\\(?:frac|dfrac|tfrac|sin|cos|tan|cot|ln|log|sqrt|pi)\b")


def _replace_grouped_thousands(s: str) -> str:
    """Convert TR/EN grouped thousands numbers (e.g. '4.500.000', '1,234,567.5') using normalize_number."""

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(1)
        val = normalize_number(tok)
        if val is None:
            return tok
        if val.is_integer():
            return str(int(val))
        return format(val, ".15g")

    return _GROUPED_THOUSANDS_RE.sub(_repl, s)


def _looks_genuinely_zero(raw: str) -> bool:
    """Return True only if `raw` legitimately denotes zero (not a SymPy misparse like '.000' or '4.500.000').

    Strips currency (`$`) and valid trailing physical / LaTeX units (e.g. `N`, `J`, `T`, `Volt`,
    `N ⋅ m`, `\\text{ J}`) before evaluating with `normalize_number`.
    """
    if not raw:
        return False
    raw_unwrapped = re.sub(r"\$([^$]+)\$", r"\1", str(raw).strip())
    s = _strip_latex_wrappers(raw_unwrapped).strip()
    if not s:
        return False
    s_repl = _replace_grouped_thousands(s)
    # Reject chained-dot strings like "2.3.4" or leading-dot junk like ".000" before float() parsing
    if _CHAINED_DOT_NUM_RE.search(s_repl) or _LEADING_DOT_NUM_RE.search(s_repl):
        return False
    # Try leading number + optional physical/LaTeX unit suffix (e.g. "0 N", "0J", "0 Volt", "0 N ⋅ m", "0 \\text{ J}", "$0")
    s_clean = re.sub(r"\\[,;! ]|\\quad|\\qquad", " ", s_repl).strip().rstrip(".,;")
    m_lead = _PHYS_LEADING_NUM_RE.match(s_clean)
    if m_lead:
        num_str = m_lead.group(1)
        pct_str = m_lead.group(2)
        rest = s_clean[m_lead.end() :]
        full_rest = (pct_str + " " + rest).strip() if pct_str else rest
        if _looks_like_unit_suffix(full_rest):
            lead_num = normalize_number(num_str)
            if lead_num is not None:
                return math.isclose(lead_num, 0.0, abs_tol=1e-15)
    num = normalize_number(s_repl)
    if num is not None:
        return math.isclose(num, 0.0, abs_tol=1e-15)
    # Genuine zero arithmetic/symbolic expression (e.g. "x - x", "sin(0)", "1.200.000 * 0")
    return bool(_GENUINE_ZERO_OP_RE.search(s_repl))


_CHEM_REV_ARROW_PAT = r"(?:⇌|⇄|\\(?:rightleftharpoons|leftrightharpoons)(?![A-Za-z])|<->|<=>)"
_CHEM_ONEWAY_ARROW_PAT = r"(?:→|⟶|\\(?:longrightarrow|rightarrow|to)(?![A-Za-z])|->|=>)"
_CHEM_ARROW_RE = re.compile(rf"(?:{_CHEM_REV_ARROW_PAT}|{_CHEM_ONEWAY_ARROW_PAT})")
_CHEM_REV_ARROW_RE = re.compile(_CHEM_REV_ARROW_PAT)
_CHEM_ONEWAY_ARROW_RE = re.compile(_CHEM_ONEWAY_ARROW_PAT)
_CHEM_SUB_SUP_TRANS = str.maketrans(
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾",
    "0123456789+-=()0123456789+-=()",
)


def _normalize_chem_equation(raw: str) -> str:
    """Normalize chemical equation/formula text for strict CASE-SENSITIVE text-only comparison."""
    s = _strip_latex_wrappers(str(raw))
    # Map reversible arrows to ⇌ and one-way arrows to →
    s = _CHEM_REV_ARROW_RE.sub("⇌", s)
    s = _CHEM_ONEWAY_ARROW_RE.sub("→", s)
    # Strip \rm, \displaystyle, \,, and $
    s = re.sub(r"\\(?:displaystyle|rm)(?![A-Za-z])", "", s)
    s = s.replace("\\,", "").replace("$", "")
    # Unwrap inline \text{...} / \mathrm{...} blocks inside equations
    for _ in range(3):
        nxt = re.sub(r"\\(?:text|mathrm|textbf|textit)\{([^{}]*)\}", r"\1", s)
        if nxt == s:
            break
        s = nxt
    # Open _{...} and ^{...} braces
    for _ in range(3):
        nxt = re.sub(r"([_^])\{([^{}]*)\}", r"\1\2", s)
        if nxt == s:
            break
        s = nxt
    # Convert Unicode subscripts/superscripts to ASCII
    s = s.translate(_CHEM_SUB_SUP_TRANS)
    # Strip all whitespace (keep letter casing intact so CO_2 != Co_2, NaCl != NACL)
    return re.sub(r"\s+", "", s)


_PERIODIC_ELEMENTS: frozenset[str] = frozenset(
    {
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
        "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
        "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
    }
)
_SORTED_ELEMENTS: tuple[str, ...] = tuple(sorted(_PERIODIC_ELEMENTS, key=len, reverse=True))
_CHEM_ALGEBRA_OP_RE = re.compile(r"[+\-*^]")


def _is_periodic_table_formula(raw: str) -> bool:
    """Return True iff `raw` (ignoring phase tags and subscripts) consists strictly of real periodic-table elements."""
    s = _normalize_chem_equation(raw)
    if not s or _CHEM_ALGEBRA_OP_RE.search(s):
        return False
    # Strip phase markers (s), (l), (g), (aq), parentheses, underscores, and digits
    stripped = re.sub(r"\((?:s|l|g|aq)\)", "", s)
    stripped = re.sub(r"[()_\d]", "", stripped)
    if not stripped or not stripped.isalpha() or not stripped.isascii():
        return False
    # Exact DP segmentation into periodic-table element symbols (case-sensitive!)
    n = len(stripped)
    dp = [False] * (n + 1)
    dp[0] = True
    for i in range(n):
        if not dp[i]:
            continue
        for el in _SORTED_ELEMENTS:
            if stripped.startswith(el, i):
                dp[i + len(el)] = True
    return dp[n]


def _should_compare_chem_case_sensitive(pred: str, gold: str) -> bool:
    """Trigger ONLY when no algebra op (+-*/^), at least one side is real elements, and ONLY casing differs."""
    np_ = _normalize_chem_equation(pred)
    ng_ = _normalize_chem_equation(gold)
    if not np_ or not ng_:
        return False
    if _CHEM_ALGEBRA_OP_RE.search(np_) or _CHEM_ALGEBRA_OP_RE.search(ng_):
        return False
    if np_ == ng_ or np_.lower() != ng_.lower():
        return False
    return _is_periodic_table_formula(pred) or _is_periodic_table_formula(gold)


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


_TR_EN_TEXT_MAP: dict[str, str] = {
    "doğu": "east",
    "east": "east",
    "batı": "west",
    "west": "west",
    "kuzey": "north",
    "north": "north",
    "güney": "south",
    "south": "south",
    "elips": "ellipse",
    "ellipse": "ellipse",
    "çember": "circle",
    "circle": "circle",
    "parabol": "parabola",
    "parabola": "parabola",
    "hiperbol": "hyperbola",
    "hyperbola": "hyperbola",
}

_PAREN_CHOICE_RE = re.compile(r"^\(\s*([A-Ea-e])\s*\)(?:\s+.*)?$")
_NUMBER_WITH_AREA_UNIT_RE = re.compile(
    r"(?i)^\s*(-?\d+(?:[.,]\d+)?)\s+"
    r"(?:cm|mm|km|m|kg|gr|g|tl|lira|metre|birim|derece)\s*(?:\^\s*[23])?\s*$"
)
_STANDALONE_TR_DECIMAL_RE = re.compile(r"^\s*(-?\d+(?:\.\d{3})*),(\d+)\s*$")


def _strip_latex_wrappers(raw: str) -> str:
    s = raw.strip()
    s = s.replace("\\$", "$").replace("\\%", "%")
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    for _ in range(3):
        m = re.fullmatch(r"\\(?:text|mathrm|textbf|textit)\{([^{}]*)\}", s)
        if not m:
            break
        s = m.group(1).strip()
    return s


_PERCENT_NUM_RE = re.compile(r"^\s*(?:%\s*(-?\d+(?:[.,]\d+)?)|(-?\d+(?:[.,]\d+)?)\s*%)\s*$")


def _normalize_expr_text(raw: str) -> str:
    """Normalize expr strings before math-verify / sympy: ∞->\\infty, %, thousands, Turkish decimal/ve, units."""
    s = _strip_latex_wrappers(raw)
    s = s.replace("∞", r"\infty")
    # Strip leading/trailing % on standalone numeric percentage ("%10" -> "10")
    m_pct = _PERCENT_NUM_RE.match(s)
    if m_pct:
        s = (m_pct.group(1) or m_pct.group(2) or s).strip()
    # Turkish conjunction between bare items ("3 ve 5" -> "3, 5")
    if not any(ch in s for ch in "()[]{}"):
        s = re.sub(r"(?i)\s+ve\s+", ", ", s)
    # English comma-thousands without spaces ("58,500" -> "58500"; never touches "1, -2" or "-2,1")
    if _EN_COMMA_THOUSANDS_RE.match(s):
        s = s.replace(",", "")
    # Turkish dot-thousands ("1.250" -> "1250"; never touches "326.5" or "4.67")
    if _TR_DOT_THOUSANDS_RE.match(s):
        s = s.replace(".", "")
    # Convert standalone Turkish decimal "326,5" or "1.234,5" -> "326.5" / "1234.5"
    # (never touches tuples/intervals like "(3/5, 8/3)" or lists like "1, -2")
    m_dec = _STANDALONE_TR_DECIMAL_RE.match(s)
    if m_dec:
        int_part = m_dec.group(1).replace(".", "")
        s = f"{int_part}.{m_dec.group(2)}"
    # Strip trailing unit from simple "<number> <unit>" like "9 cm^2" -> "9"
    m_unit = _NUMBER_WITH_AREA_UNIT_RE.match(s)
    if m_unit:
        s = m_unit.group(1).replace(",", ".")
    return s


def _bare_comma_list_parts(s: str) -> list[str] | None:
    """Split a bare (unparenthesized) comma-separated answer list like '1, -2'."""
    if "," not in s or any(ch in s for ch in "()[]{}"):
        return None
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return parts if len(parts) >= 2 else None


def _extract_paren_choice(raw: str) -> str | None:
    """Extract choice letter from '(C) Düzlem', '(C)', '\\text{(C)}'."""
    s = _strip_latex_wrappers(raw).strip()
    m = _PAREN_CHOICE_RE.match(s)
    if m:
        return m.group(1).upper()
    return None


def _canonical_tr_en_word(raw: str) -> str | None:
    s = _turkish_lower(_strip_latex_wrappers(raw)).strip(" .!?;:")
    return _TR_EN_TEXT_MAP.get(s)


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
    s = _clean_latex_spacing(s)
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


_PLACEHOLDER_RE = re.compile(
    r"(?i)^(?:<[^<>]{1,30}>|\.{2,}|_{2,}|cevap|sonuç|yanıt|ifade|sayı)$"
)
_LEADING_MARKER_PREFIX_RE = re.compile(
    r"(?i)^(?:[*_`~]+\s*)*(?:doğru\s+)?(?:cevap|sonuç|yanıt)\s*[*_`~]*\s*[:\-]\s*"
)


def _clean_extracted_value(raw: str, *, answer_type: str | None = None) -> str | None:
    """Clean markdown bold/punctuation and repeated 'Cevap:' prefixes; reject placeholders."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    trailing_punct_re = r"[.?]+$" if answer_type == "expr" else r"[.!?]+$"
    # Strip repeated leading bold / marker prefixes (e.g. "Cevap: Cevap: 126", "**Cevap:** 126")
    for _ in range(5):
        s_prev = s
        s = re.sub(r"^(?:\*\*|__|``|`|\*)\s*", "", s)
        s = re.sub(r"\s*(?:\*\*|__|``|`|\*)$", "", s)
        s = _LEADING_MARKER_PREFIX_RE.sub("", s).strip()
        # Clean trailing markdown/punctuation without hurting decimals, times, or expr factorials
        s = re.sub(r"[\s*`~]+$", "", s)
        s = re.sub(trailing_punct_re, "", s).strip()
        if s == s_prev:
            break
    if not s or _PLACEHOLDER_RE.match(s):
        return None
    return s


def _extract_last_equals_number_str(segment: str) -> str | None:
    """Extract the number right after the last '=' sign in `segment` (e.g. '9 × 4 = 36 saat.')."""
    matches = list(re.finditer(r"=\s*([^\n=]+)", segment))
    for m in reversed(matches):
        rhs = m.group(1).strip()
        num = _extract_first_number_str(rhs)
        if num is not None:
            return num
    return None


def _extract_marker_candidates(segment: str) -> list[str]:
    """Return all marker-line values (Cevap:, Sonuç:, Yanıt:, ####) in order."""
    marker_re = re.compile(
        r"(?im)(?:^|\n)\s*(?:[*_`~]+\s*)*(?:####|(?:doğru\s+)?(?:cevap|sonuç|yanıt)\s*[*_`~]*\s*[:\-])\s*(.+)$"
    )
    matches = list(marker_re.finditer(segment))
    if not matches:
        inline_re = re.compile(
            r"(?i)(?:[*_`~]+\s*)*(?:doğru\s+cevap|cevap|sonuç|yanıt)\s*[*_`~]*\s*[:\-]\s*([^\n]+)"
        )
        matches = list(inline_re.finditer(segment))
    return [m.group(1).strip() for m in matches]


def _extract_marker_line(segment: str, *, answer_type: str | None = None) -> str | None:
    for raw_val in reversed(_extract_marker_candidates(segment)):
        cleaned = _clean_extracted_value(raw_val, answer_type=answer_type)
        if cleaned is not None:
            return cleaned
    return None


def extract_answer(text: str, *, answer_type: str | None = None) -> str | None:
    """Extract the final predicted answer from a model completion."""
    if not text or not isinstance(text, str):
        return None

    post_think = _split_post_think(text)

    # 1. \boxed{...} — prefer post-</think>, fallback to full text; clean & skip placeholders
    for seg in (post_think, text):
        for raw_boxed in reversed(_extract_all_boxed(seg)):
            ans = _clean_extracted_value(raw_boxed, answer_type=answer_type)
            if ans is None:
                continue
            if answer_type == "choice":
                ch = _extract_choice_from_segment(ans)
                return ch or ans
            return ans

    # Special handling for choice
    if answer_type == "choice":
        for seg in (post_think, text):
            marker = _extract_marker_line(seg, answer_type=answer_type)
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
            marker = _extract_marker_line(seg, answer_type=answer_type)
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
        marker = _extract_marker_line(seg, answer_type=answer_type)
        if marker:
            if answer_type != "expr":
                return _extract_number_from_marker(marker, answer_type=answer_type)
            return marker

    # 3. Last "= x" or last number after </think>
    if "</think>" in text:
        eq_num = _extract_last_equals_number_str(post_think)
        if eq_num is not None:
            return eq_num
        num = _extract_last_number_str(post_think)
        if num is not None:
            return num

    # 4. Last "= x" or last number in full text
    eq_num = _extract_last_equals_number_str(text)
    if eq_num is not None:
        return eq_num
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
    s = _replace_grouped_thousands(s)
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
    # Prevent SymPy implicit_multiplication_application from turning "2.3.4" into 2.3 * .4
    if _CHAINED_DOT_NUM_RE.search(s):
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


def _sympy_is_zero(expr: Any) -> bool:
    if expr == 0 or expr == sp.S.Zero or getattr(expr, "is_zero", None) is True:
        return True
    if getattr(expr, "is_number", False) and hasattr(expr, "evalf"):
        try:
            v = float(expr.evalf())
            return math.isfinite(v) and v == 0.0
        except (TypeError, ValueError, OverflowError):
            return False
    return False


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
        s1 = sp.simplify(e1)
        s2 = sp.simplify(e2)
        if _sympy_is_zero(s1) and _sympy_is_zero(s2):
            return _looks_genuinely_zero(pred) and _looks_genuinely_zero(gold)
        return bool(_sympy_is_zero(sp.simplify(s1 - s2)))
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


def _math_verify_equal(pred: str, gold: str) -> bool | None:
    """Use `math-verify` for symbolic/LaTeX equivalence.

    Runs $-wrapped LaTeX pass FIRST; falls back to raw-text pass ONLY when
    $-wrapped fails to parse AND neither pred nor gold contains '\\'.
    Returns True/False if parsed, or None if unavailable/unparseable.
    """
    try:
        from math_verify import parse, verify
    except Exception:
        return None

    # Bare unordered comma lists ("1, -2" vs "-2,1", "3 ve 5" vs "3, 5"):
    # Check BEFORE Turkish-decimal normalization converts "-2,1" into "-2.1" when the
    # counterpart ("1, -2") is clearly a comma/ve list.
    p_raw_list = re.sub(r"(?i)\s+ve\s+", ", ", _strip_latex_wrappers(pred))
    g_raw_list = re.sub(r"(?i)\s+ve\s+", ", ", _strip_latex_wrappers(gold))
    p_parts = _bare_comma_list_parts(p_raw_list)
    g_parts = _bare_comma_list_parts(g_raw_list)
    if (
        p_parts is not None
        and g_parts is not None
        and not _EN_COMMA_THOUSANDS_RE.match(p_raw_list)
        and not _EN_COMMA_THOUSANDS_RE.match(g_raw_list)
        and (
            ", " in p_raw_list
            or ", " in g_raw_list
            or len(p_parts) >= 3
            or len(g_parts) >= 3
        )
    ):
        if len(p_parts) != len(g_parts):
            return False
        remaining = list(g_parts)
        for pp in p_parts:
            matched_idx = None
            for idx, gp in enumerate(remaining):
                if answers_equal(pp, gp, answer_type="expr"):
                    matched_idx = idx
                    break
            if matched_idx is None:
                return False
            remaining.pop(matched_idx)
        return True

    p_norm = _normalize_expr_text(pred)
    g_norm = _normalize_expr_text(gold)

    try:
        g_tex = parse(_wrap_latex_dollar(g_norm))
        p_tex = parse(_wrap_latex_dollar(p_norm))
        if g_tex and p_tex:
            return bool(verify(g_tex, p_tex))

        # Raw-text pass ONLY if $-wrapped failed AND neither pred nor gold contains '\'
        if "\\" not in pred and "\\" not in gold and "\\" not in p_norm and "\\" not in g_norm:
            g_raw = parse(g_norm)
            p_raw = parse(p_norm)
            if g_raw and p_raw:
                return bool(verify(g_raw, p_raw))
    except Exception:
        return None
    return None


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

    # 2B. Choice answers inside expr sets (e.g. "(C) Düzlem" == "\text{(C)}")
    if answer_type == "expr":
        # Chemical equations containing any reaction arrow: ONLY normalized text equality
        if _CHEM_ARROW_RE.search(pred_s) or _CHEM_ARROW_RE.search(gold_s):
            return _normalize_chem_equation(pred_s) == _normalize_chem_equation(gold_s)

        p_pc = _extract_paren_choice(pred_s)
        g_pc = _extract_paren_choice(gold_s)
        if p_pc is not None and g_pc is not None:
            return p_pc == g_pc
        if g_pc is not None and re.fullmatch(r"[A-Ea-e]", _strip_latex_wrappers(pred_s)):
            return _strip_latex_wrappers(pred_s).upper() == g_pc
        if p_pc is not None and re.fullmatch(r"[A-Ea-e]", _strip_latex_wrappers(gold_s)):
            return p_pc == _strip_latex_wrappers(gold_s).upper()

        # 2C. Small TR <-> EN canonical text mapping (directions & conic sections)
        p_word = _canonical_tr_en_word(pred_s)
        g_word = _canonical_tr_en_word(gold_s)
        if p_word is not None and g_word is not None:
            return p_word == g_word

        # 2D. Symbolic / LaTeX expressions via math-verify ($-wrapped first)
        # Periodic-table formulas differing ONLY in letter case (e.g. CO_2 vs Co_2, NaCl vs NACL) -> False!
        if _should_compare_chem_case_sensitive(pred_s, gold_s):
            return False
        # Reject leading-dot / chained-dot zero misparses (e.g. ".000" vs "0") before math-verify
        if (
            (_LEADING_DOT_NUM_RE.search(pred_s) and not _looks_genuinely_zero(pred_s))
            or (_LEADING_DOT_NUM_RE.search(gold_s) and not _looks_genuinely_zero(gold_s))
        ):
            return False
        mv = _math_verify_equal(pred_s, gold_s)
        if mv is True:
            return True
        if mv is False:
            # math-verify parsed both sides in LaTeX and proved non-equivalence
            return False

    # 3. Exact fraction check when both are integer fractions
    p_frac = _try_exact_fraction(pred_s)
    g_frac = _try_exact_fraction(gold_s)
    if p_frac is not None and g_frac is not None:
        return p_frac == g_frac

    # 4. Numeric comparison (strictly reject fake zeros like ".000" vs "0")
    p_num = normalize_number(pred_s, answer_type=answer_type)
    g_num = normalize_number(gold_s, answer_type=answer_type)
    if p_num is not None and g_num is not None:
        if p_num == 0.0 and g_num == 0.0:
            return _looks_genuinely_zero(pred_s) and _looks_genuinely_zero(gold_s)
        return math.isclose(p_num, g_num, rel_tol=rel_tol, abs_tol=abs_tol)

    # 5. SymPy algebraic / LaTeX expression comparison
    if _sympy_equal(pred_s, gold_s):
        return True

    # 6. Normalized string fallback (case-sensitive ONLY for real periodic-table formulas differing in case)
    if _should_compare_chem_case_sensitive(pred_s, gold_s):
        return False
    return _turkish_lower(_strip_latex_wrappers(pred_s)) == _turkish_lower(
        _strip_latex_wrappers(gold_s)
    )


_PHYS_TEXT_CMD_RE = re.compile(
    r"\\(?:text|mathrm|textbf|textit|mathbf|operatorname|unit|rm)\s*\{([^{}]*)\}"
)
_PHYS_DEG_RE = re.compile(r"(?:\^\s*\{?\s*(?:\\circ|o|°)\s*\}?|°)\s*[CFKcfk]?\b")
_PHYS_SCI_RE = re.compile(
    r"^\s*[$₺€£]?\s*(-?\d+(?:[.,]\d+)?)\s*"
    r"(?:(?:\\times|\\cdot|[xX×*])\s*10\s*\^?\s*\{?\s*([+-]?\d+)\s*\}?|[eE]\s*([+-]?\d+))"
)
_PHYS_ASSIGN_PREFIX_RE = re.compile(r"^\s*(?:\\?[A-Za-z][A-Za-z0-9_{}^\\]*)\s*=\s*")
_PHYS_LEADING_NUM_RE = re.compile(
    r"^\s*[$₺€£]?\s*(-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|\d{1,3}(?:\.\d{3})+(?:,\d+)?(?!\d)|\d+(?:[.,]\d+)?))\s*(%?)"
)
_PHYS_LEADING_LATEX_FRAC_RE = re.compile(
    r"^\s*(-?\\(?:d|t)?frac\{\s*-?\d+(?:\.\d+)?\s*\}\{\s*-?\d+(?:\.\d+)?\s*\})"
)
_PHYS_LEADING_PLAIN_FRAC_RE = re.compile(r"^\s*(-?\d+\s*/\s*\d+)(?!\s*[A-Za-z])")
_PHYS_AMBIGUOUS_3DEC_RE = re.compile(r"\b\d{1,3}[.,]\d{3}\b")
_EN_PLAIN_NUM_RE = re.compile(r"^\s*[$₺€£]?\s*(-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?))\s*%?\s*$")
_EN_PLAIN_FRAC_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")
_EN_LATEX_FRAC_RE = re.compile(r"^\s*(-?)\\(?:d|t)?frac\{\s*(-?\d+(?:\.\d+)?)\s*\}\{\s*(\d+(?:\.\d+)?)\s*\}\s*$")

_PHYS_FORBIDDEN_MATH_CMD_RE = re.compile(
    r"\\(?:sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|sinh|cosh|tanh|ln|log|exp|sqrt|lim|sum|prod|int|rightarrow|to|leftrightarrow|le|ge)\b"
)
_PHYS_EXP_RE = re.compile(r"\^\s*(?:\{\s*[+-]?\d+\s*\}|\(\s*[+-]?\d+\s*\)|[+-]?\d+)")

# Recognized physical unit tokens (case-sensitive SI symbols + multi-char unit names)
_KNOWN_SI_UNIT_TOKENS: frozenset[str] = frozenset(
    {
        "m", "km", "cm", "mm", "dm", "um", "µm", "μm", "nm", "pm", "fm", "mi", "ft", "in", "inch", "inches", "inç", "yd", "Å",
        "s", "sec", "ms", "us", "µs", "μs", "ns", "ps", "min", "hr", "hrs", "h", "day", "days", "yr", "yrs",
        "g", "kg", "mg", "ug", "µg", "μg", "lb", "lbs", "oz", "amu", "u", "Da", "kDa",
        "mol", "mmol", "kmol", "umol", "µmol", "μmol", "M", "mM", "uM", "µM", "μM", "nM",
        "K", "C", "F", "oC", "oF", "deg", "rad", "sr", "rev", "rpm",
        "J", "kJ", "MJ", "GJ", "mJ", "cal", "kcal", "eV", "keV", "MeV", "GeV", "Wh", "kWh", "BTU",
        "W", "kW", "MW", "GW", "mW", "hp",
        "N", "kN", "MN", "mN", "dyn",
        "Pa", "kPa", "MPa", "GPa", "atm", "bar", "mbar", "torr", "mmHg", "psi",
        "L", "l", "mL", "ml", "dL", "dl", "uL", "µL", "μL", "gal",
        "V", "mV", "kV", "MV", "A", "mA", "uA", "µA", "μA", "kA",
        "mC", "uC", "µC", "μC", "nC", "pC", "mF", "uF", "µF", "μF", "nF", "pF",
        "H", "mH", "uH", "µH", "μH", "Ω", "kΩ", "MΩ", "ohm", "ohms", "S",
        "T", "mT", "uT", "µT", "μT", "G", "Wb",
        "Hz", "kHz", "MHz", "GHz", "THz",
        "ppm", "ppb", "TL", "USD", "EUR",
    }
)
_KNOWN_LOWER_UNIT_WORDS: frozenset[str] = frozenset(
    {
        "electrons", "electron", "protons", "proton", "neutrons", "neutron",
        "photons", "photon", "atoms", "atom", "molecules", "molecule",
        "ions", "ion", "muons", "muon", "particles", "particle",
        "meters", "metres", "meter", "metre", "seconds", "second", "saniye",
        "minutes", "minute", "dakika", "hours", "hour", "saat", "days", "day", "gün",
        "years", "year", "yıl", "inches", "inch", "inç", "grams", "gram", "kilograms", "kilogram",
        "liters", "litres", "liter", "litre", "newtons", "newton",
        "joules", "joule", "watts", "watt", "volts", "volt", "amperes", "ampere", "amper",
        "kelvin", "kelvins", "celsius", "fahrenheit", "degrees", "degree", "derece",
        "dollars", "dollar", "dolar", "lira", "cents", "cent",
        "unfavorable", "favorable", "units", "unit", "birim", "percent", "yüzde",
        "radians", "radian", "hertz", "pascals", "pascal", "moles", "mole",
        "coulombs", "coulomb", "ohms", "teslas", "tesla", "farads", "farad",
    }
)
_SORTED_COMPOUND_SI = sorted(
    (t for t in _KNOWN_SI_UNIT_TOKENS if len(t) >= 1 and t.isalpha()),
    key=len,
    reverse=True,
)


def _is_valid_unit_token(tok: str) -> bool:
    if not tok:
        return True
    if tok in _KNOWN_SI_UNIT_TOKENS or tok.lower() in _KNOWN_LOWER_UNIT_WORDS:
        return True
    # Allow glued SI products like "kgm", "Kmol", "Nm" (length >= 2) if cleanly factorizable
    if len(tok) >= 2:
        n = len(tok)
        dp = [False] * (n + 1)
        dp[0] = True
        for i in range(n):
            if not dp[i]:
                continue
            for piece in _SORTED_COMPOUND_SI:
                if tok.startswith(piece, i):
                    dp[i + len(piece)] = True
        if dp[n]:
            return True
    return False


def _unwrap_text_blocks(s: str) -> str:
    for _ in range(3):
        nxt = _PHYS_TEXT_CMD_RE.sub(lambda m: f" {m.group(1)} ", s)
        if nxt == s:
            break
        s = nxt
    return s


_UNIT_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{\s*([^{}]+?)\s*\}\{\s*([^{}]+?)\s*\}")


def _clean_latex_spacing(s: str) -> str:
    """Clean LaTeX negative/thin/escaped spaces (`\\!`, `\\ `, `\\,`) and escaped dollar (`\\$`)."""
    out = s.replace("\\$", "$")
    out = out.replace("\\!", "")
    out = re.sub(r"\\(?=[ ])", "", out)
    out = out.replace("\\,", "")
    return out


def _looks_like_unit_suffix(rest: str) -> bool:
    """Return True iff `rest` (the text after a numeric value) is a valid physical unit suffix, NOT math/algebra."""
    r = rest.strip().rstrip(".,;")
    if not r:
        return True
    # Disqualify equations, sums, arrows, inequalities, math functions, commas outside \text{}
    if any(sym in r for sym in ("=", "+", "->", "<", ">", ";")):
        return False
    if _PHYS_FORBIDDEN_MATH_CMD_RE.search(r):
        return False
    # Strip exponents before checking for stray '-' (negative exponents like s^-1 / s^{-1} / s^(-1) are allowed)
    r_no_exp = _PHYS_EXP_RE.sub("", r)
    if "-" in r_no_exp:
        return False

    unwrapped = _unwrap_text_blocks(r_no_exp)
    if "," in unwrapped:
        return False
    # Convert LaTeX fraction units like \frac{N}{C} -> N/C before checking remaining backslash commands
    for _ in range(3):
        nxt = _UNIT_FRAC_RE.sub(lambda m: f"{m.group(1).strip()}/{m.group(2).strip()}", unwrapped)
        if nxt == unwrapped:
            break
        unwrapped = nxt
    # Remove degree markers and LaTeX spacing/multiplication commands
    unwrapped = _PHYS_DEG_RE.sub(" ", unwrapped)
    unwrapped = re.sub(r"\\mu\b", "μ", unwrapped)
    unwrapped = unwrapped.replace("µ", "μ")
    unwrapped = re.sub(r"μ\s+([A-Za-z])", r"μ\1", unwrapped)
    unwrapped = re.sub(r"\\(?:cdot|times|rm|left|right|[,;! ]|quad|qquad)", " ", unwrapped)
    # Any remaining backslash command means non-unit LaTeX (e.g. \pi, \alpha, \sqrt)
    if "\\" in unwrapped:
        return False
    # Check that remaining punctuation is only unit separators (incl. Unicode dot operator ⋅)
    if re.search(r"[^A-Za-zÇĞİÖŞÜçğıöşüµμΩÅ°%$₺€£0-9\s/·⋅*.()]", unwrapped):
        return False
    # Standalone digits outside exponents are not units (except e.g. already stripped ^2)
    alpha_tokens = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşüµμΩÅ]+", unwrapped)
    if not alpha_tokens:
        # Pure symbols like "%", "°", "$" are valid units
        return bool(re.search(r"[%°$₺€£]", unwrapped) or not unwrapped.strip())
    return all(_is_valid_unit_token(tok) for tok in alpha_tokens)


def _canonicalize_unit_suffix(rest: str) -> str | None:
    """Normalize a verified physical unit suffix to a canonical comparison key (or None if unitless)."""
    r = rest.strip().rstrip(".,;")
    if not r:
        return None
    u = _unwrap_text_blocks(r)
    # Convert LaTeX fraction units like \frac{N}{C} -> N/C
    for _ in range(3):
        nxt = _UNIT_FRAC_RE.sub(lambda m: f"{m.group(1).strip()}/{m.group(2).strip()}", u)
        if nxt == u:
            break
        u = nxt
    u = re.sub(r"\\mu\b", "μ", u)
    u = u.replace("µ", "μ")
    u = re.sub(r"μ\s+([A-Za-z])", r"μ\1", u)
    u = re.sub(r"\\(?:rm|left|right|[,;! ]|quad|qquad)", " ", u)
    u = u.replace("\\cdot", "*").replace("·", "*").replace("⋅", "*").replace("×", "*")
    u = u.replace("²", "^2").replace("³", "^3")
    # Degree / temperature canonicalization
    u = re.sub(r"(?:\^\s*\{?\s*(?:\\circ|o|°)\s*\}?|°)\s*C\b", " degC ", u)
    u = re.sub(r"(?:\^\s*\{?\s*(?:\\circ|o|°)\s*\}?|°)\s*F\b", " degF ", u)
    u = re.sub(r"(?:\^\s*\{?\s*(?:\\circ|o|°)\s*\}?|°)", " deg ", u)
    # Normalize exponents: ^{-1}, ^(-1), ^-1 -> ^-1 ; ^{2}, ^(2) -> ^2
    u = re.sub(r"\^\s*\{\s*([+-]?\d+)\s*\}", r"^\1", u)
    u = re.sub(r"\^\s*\(\s*([+-]?\d+)\s*\)", r"^\1", u)
    u = re.sub(r"\s+", " ", u).strip()
    if not u:
        return None
    # Ignore pure currency prefix/suffix when comparing against currency-less numbers
    if u in {"$", "₺", "€", "£", "USD", "TL", "EUR", "dollars", "dollar", "dolar", "lira"}:
        return None
    # Normalize common unit word aliases (word-boundary safe)
    aliases = (
        (r"\bsec\b|\bseconds?\b|\bsaniye\b", "s"),
        (r"\bdays?\b|\bgün\b", "day"),
        (r"\bhours?\b|\bhrs?\b|\bsaat\b", "hr"),
        (r"\bminutes?\b|\bdakika\b", "min"),
        (r"\byears?\b|\byrs?\b|\byıl\b", "yr"),
        (r"\binches\b|\binch\b|\binç\b", "in"),
        (r"\bmetres?\b|\bmeters?\b|\bmetre\b", "m"),
        (r"\blitres?\b|\bliters?\b|\blitre\b", "L"),
        (r"\bkilograms?\b|\bkilogram\b", "kg"),
        (r"\bgrams?\b|\bgram\b", "g"),
        (r"\bnewtons?\b", "N"),
        (r"\bjoules?\b", "J"),
        (r"\bwatts?\b", "W"),
        (r"\bvolts?\b", "V"),
        (r"\bamperes?\b|\bamper\b", "A"),
        (r"\bkelvins?\b", "K"),
        (r"\bdegrees?\b|\bderece\b", "deg"),
        (r"\bradians?\b", "rad"),
        (r"\bmoles?\b", "mol"),
        (r"\bhertz\b", "Hz"),
        (r"\bpascals?\b", "Pa"),
    )
    for pat, repl in aliases:
        u = re.sub(pat, repl, u, flags=re.IGNORECASE)
    # Collapse spaces around operators and exponents, normalize common compound physics units
    u = re.sub(r"\s*\^\s*", "^", u)
    u = re.sub(r"\s*([/*()])\s*", r"\1", u)
    u = re.sub(r"\s+", "*", u)
    # Case-sensitive molarity equivalence: M <-> mol/L (NEVER conflate M with m!)
    if u in {"M", "mol/L", "mol/l"}:
        return "mol/L"
    if u in {"J/Kmol", "J/(Kmol)", "J/(K*mol)", "J/(mol*K)", "J*K^-1*mol^-1"}:
        return "J/(K*mol)"
    if u in {"m/s^2", "m*s^-2"}:
        return "m/s^2"
    if u in {"m/s", "m*s^-1"}:
        return "m/s"
    if u in {"s^-1", "1/s"}:
        return "s^-1"
    return u


def _normalize_number_en(raw: str) -> float | None:
    """Parse an English-locale number ('.' decimal, ',' thousands) without Turkish dot-thousands misread."""
    if not raw:
        return None
    s = _clean_latex_spacing(raw.strip())
    if s.endswith("$") and not s.startswith("$"):
        s = re.sub(r"\s*\$+\s*$", "", s).strip()
    m_num = _EN_PLAIN_NUM_RE.match(s)
    if m_num:
        cleaned = m_num.group(1).replace(",", "")
        try:
            val = float(cleaned)
            return val if math.isfinite(val) else None
        except ValueError:
            return None
    m_frac = _EN_PLAIN_FRAC_RE.match(s) or _EN_LATEX_FRAC_RE.match(s)
    if m_frac:
        try:
            if m_frac.lastindex == 3:
                sign = -1.0 if m_frac.group(1) == "-" else 1.0
                num = sign * float(m_frac.group(2))
                den = float(m_frac.group(3))
            else:
                num = float(m_frac.group(1))
                den = float(m_frac.group(2))
            if den != 0:
                val = num / den
                return val if math.isfinite(val) else None
        except ValueError:
            return None
    return None


def _parse_physical_with_meta(
    raw: str,
    *,
    number_locale: str = "tr",
) -> tuple[float, str | None, int | None, int | None] | None:
    """Parse `(value, canonical_unit, sci_mantissa_decimals, sci_exp)` or None if not a physical quantity."""
    if number_locale not in {"tr", "en"}:
        raise ValueError(f"Unsupported number_locale: {number_locale!r} (expected 'tr' or 'en')")
    if not raw:
        return None
    # Clean LaTeX spacing (\!, \ , \,) and escaped currency (\$) before unwrapping/parsing
    raw_clean = _clean_latex_spacing(str(raw).strip())
    # Unwrap inline $...$ pairs BEFORE _strip_latex_wrappers (e.g. "$2.85 \times 10^4$ moles")
    raw_unwrapped = re.sub(r"\$([^$]+)\$", r"\1", raw_clean)
    s = _strip_latex_wrappers(raw_unwrapped)
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = re.sub(r"\\mu\b", "μ", s)
    s = re.sub(r"\\[;]|\\quad|\\qquad|\\approx|\\sim|~", " ", s)
    s = s.strip().rstrip(".,;")
    if not s:
        return None

    # Check trailing escaped \$ as currency unit as well as bare $
    s = re.sub(r"\s*\$+\s*$", "", s).strip() if s.endswith("$") and not s.startswith("$") else s
    if "=" in s:
        if s.count("=") == 1:
            lhs, rhs = s.split("=", 1)
            if len(lhs.strip()) <= 16 and re.fullmatch(r"\\?[A-Za-z][A-Za-z0-9_{}]*", lhs.strip()):
                s = rhs.strip()
            else:
                return None
        else:
            return None

    # Disqualify arrows / inequalities immediately
    if any(tok in s for tok in ("->", "\\rightarrow", "\\to", "\\leftrightarrow", "<", ">")):
        return None

    def _parse_num_locale(tok: str) -> float | None:
        if number_locale == "en":
            return _normalize_number_en(tok)
        return normalize_number(tok)

    # 1. Scientific notation at start: "-4.34e-18 J", "3.84 \times 10^{15} s^{-1}", "1.4 \times 10^{3} \text{N}"
    m_sci = _PHYS_SCI_RE.match(s)
    if m_sci:
        rest = s[m_sci.end() :]
        if _looks_like_unit_suffix(rest):
            mantissa_raw = m_sci.group(1).replace(",", ".")
            exp_str = m_sci.group(2) if m_sci.group(2) is not None else m_sci.group(3)
            try:
                exp_int = int(exp_str)
                val = float(mantissa_raw) * (10.0 ** exp_int)
                if math.isfinite(val):
                    dec = len(mantissa_raw.split(".", 1)[1]) if "." in mantissa_raw else 0
                    return val, _canonicalize_unit_suffix(rest), dec, exp_int
            except (ValueError, OverflowError):
                pass
        return None

    # 2. Leading LaTeX fraction: "\dfrac{40}{3} \text{ m}"
    m_lfrac = _PHYS_LEADING_LATEX_FRAC_RE.match(s)
    if m_lfrac:
        rest = s[m_lfrac.end() :]
        if _looks_like_unit_suffix(rest):
            val = _parse_num_locale(m_lfrac.group(1))
            if val is not None and math.isfinite(val):
                return float(val), _canonicalize_unit_suffix(rest), None, None
        return None

    # 3. Leading plain integer fraction: "40/3 m"
    m_pfrac = _PHYS_LEADING_PLAIN_FRAC_RE.match(s)
    if m_pfrac:
        rest = s[m_pfrac.end() :]
        if _looks_like_unit_suffix(rest):
            val = _parse_num_locale(m_pfrac.group(1))
            if val is not None and math.isfinite(val):
                return float(val), _canonicalize_unit_suffix(rest), None, None
        return None

    # 4. Leading plain number + optional physical unit suffix (e.g. "1730 \text{ J}", "1.20 \text{ m/s}^2")
    m_lead = _PHYS_LEADING_NUM_RE.match(s)
    if m_lead:
        num_str = m_lead.group(1)
        pct_str = m_lead.group(2)
        rest = s[m_lead.end() :]
        full_rest = (pct_str + " " + rest).strip() if pct_str else rest
        if _looks_like_unit_suffix(full_rest):
            val = _parse_num_locale(num_str)
            if val is not None and math.isfinite(val):
                return float(val), _canonicalize_unit_suffix(full_rest), None, None
        # If leading number had non-unit trailing math (e.g. "2 x^3 - 1", "4n+1", "2kq/d^2"),
        # fall through ONLY to pure constant SymPy check (which rejects any free_symbols!)

    # 5. Pure numeric symbolic constant without free variables (e.g. "2\sqrt{13}", "\frac{\pi}{4}")
    if not _PHYS_FORBIDDEN_MATH_CMD_RE.search(s) or "\\sqrt" in s:
        sym = _parse_sympy_expr(s)
        if sym is not None and hasattr(sym, "evalf") and getattr(sym, "free_symbols", None) == set():
            try:
                val = float(sym.evalf())
                if math.isfinite(val):
                    return val, None, None, None
            except (TypeError, ValueError, OverflowError, AttributeError):
                pass

    return None


def parse_physical_quantity(raw: str, *, number_locale: str = "tr") -> float | None:
    """Parse a numeric or physical-quantity answer (units, \\text{}, sci notation, \\dfrac) into float.

    Returns None for algebraic expressions/equations (e.g. `2 x^3 - 1`, `3\\cos(x)`, `4n+1`, `2kq/d^2`).
    """
    parsed = _parse_physical_with_meta(raw, number_locale=number_locale)
    return parsed[0] if parsed is not None else None


def extract_canonical_unit(raw: str, *, number_locale: str = "en") -> str | None:
    """Extract canonical physical unit from a physical quantity string, or None if unitless/unrecognized."""
    parsed = _parse_physical_with_meta(raw, number_locale=number_locale)
    return parsed[1] if parsed is not None else None


def _floats_rel_close(
    p_val: float,
    g_val: float,
    rel_tol: float,
    *,
    p_sci: tuple[int | None, int | None] = (None, None),
    g_sci: tuple[int | None, int | None] = (None, None),
) -> bool:
    if not (math.isfinite(p_val) and math.isfinite(g_val)):
        return False
    if p_val == 0.0 and g_val == 0.0:
        return True
    if p_val == 0.0 or g_val == 0.0:
        return False
    if (p_val > 0) != (g_val > 0):
        return False
    rel_diff = abs(p_val - g_val) / max(abs(p_val), abs(g_val))
    if rel_diff <= rel_tol:
        return True
    # Allow exact significant-figure rounding in scientific notation (e.g. 3.84e15 vs 3.8e15)
    # capped strictly at 2 * rel_tol (<= 2%) so large discrepancies like 350 vs 341.7 stay False
    p_dec, p_exp = p_sci
    g_dec, g_exp = g_sci
    if rel_diff <= min(0.02, 2.0 * rel_tol) and p_exp is not None and g_exp is not None and p_exp == g_exp:
        scale = 10.0 ** p_exp
        pm = p_val / scale
        gm = g_val / scale
        if p_dec is not None and g_dec is not None:
            lo_dec = min(p_dec, g_dec)
            if math.isclose(round(pm, lo_dec), round(gm, lo_dec), abs_tol=1e-9):
                return True
    return False


def compare_answers(
    pred: str | None,
    gold: str | None,
    *,
    answer_type: str | None = None,
    source: str | None = None,
    rel_tol: float | None = 0.01,
) -> bool:
    """Compare pred vs gold.

    - WebInstruct (`int`, `float`, `percentage`, `frac`, `expr`): parses English-locale GOLD
      (`"."` decimal, `","` thousands), verifies physical units (rejecting unit conflicts like
      `"3 s"` vs `"3 m"` and never stripping algebraic expressions as units), tries dual TR/EN
      reading on ambiguous prediction patterns (`\\d{1,3}[.,]\\d{3}`), and applies `rel_tol`.
    - DAPO, eval, `choice`, and `code`: strict exact `answers_equal` with Turkish number rules.
    """
    if pred is None or gold is None:
        return False

    pred_s = str(pred).strip()
    gold_s = str(gold).strip()
    if not pred_s or not gold_s:
        return False

    atype = (answer_type or "expr").strip().lower()

    # Chemical equations containing any reaction arrow in expr mode: ONLY normalized text equality
    if atype == "expr" and (_CHEM_ARROW_RE.search(pred_s) or _CHEM_ARROW_RE.search(gold_s)):
        return _normalize_chem_equation(pred_s) == _normalize_chem_equation(gold_s)

    is_webinstruct = bool(source and "webinstruct" in str(source).lower())

    if is_webinstruct and atype in {"int", "float", "percentage", "percent", "frac", "expr"} and rel_tol is not None and rel_tol > 0:
        g_meta = _parse_physical_with_meta(gold_s, number_locale="en")
        pred_metas: list[tuple[float, str | None, int | None, int | None]] = []
        p_tr = _parse_physical_with_meta(pred_s, number_locale="tr")
        if p_tr is not None:
            pred_metas.append(p_tr)
        if _PHYS_AMBIGUOUS_3DEC_RE.search(pred_s) or p_tr is None or "." in pred_s or "," in pred_s:
            p_en = _parse_physical_with_meta(pred_s, number_locale="en")
            if p_en is not None and all(pm[0] != p_en[0] or pm[1] != p_en[1] for pm in pred_metas):
                pred_metas.append(p_en)

        if g_meta is not None and pred_metas:
            g_val, g_unit, g_dec, g_exp = g_meta
            # Unit conflict check: if BOTH sides have recognized units and they differ -> False
            for p_val, p_unit, p_dec, p_exp in pred_metas:
                if p_unit is not None and g_unit is not None and p_unit != g_unit:
                    continue
                if p_val == 0.0 and g_val == 0.0:
                    if _looks_genuinely_zero(pred_s) and _looks_genuinely_zero(gold_s):
                        return True
                    continue
                if _floats_rel_close(
                    p_val,
                    g_val,
                    rel_tol,
                    p_sci=(p_dec, p_exp),
                    g_sci=(g_dec, g_exp),
                ):
                    return True
            return False

    return answers_equal(pred_s, gold_s, answer_type=answer_type)
