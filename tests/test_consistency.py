"""Unit tests for Faz 4 three-state consistency check (src/bilgecot/data/consistency.py)."""

from __future__ import annotations

import pytest

from bilgecot.data.consistency import check_consistency


@pytest.mark.parametrize(
    ("reasoning", "final_extracted", "answer_type", "source", "expected"),
    [
        # Consistent: final answer appears normalized in tail 1500 chars
        ("...7+8 = 15.\n\nO halde cevap 15.", "15", "int", "barandinho_dapo_math", "consistent"),
        ("a_{10} = 983.04.\n\nCevap 983.", "983", "int", "barandinho_dapo_math", "consistent"),
        ("Sonuç olarak değerimiz 12.5 olarak bulunur.", "12.5", "float", "barandinho_webinstruct", "consistent"),
        (r"Buradan \boxed{15} elde ederiz.", "15", "int", "barandinho_dapo_math", "consistent"),
        # Requested false-positive regressions (NONE may be contradiction!)
        (
            "...8.75 × 10^{6} V/m.\n\nCevabı kutu içinde belirtmeliyim.",
            r"8.75 \times 10^{6} \, \text{V/m}",
            "expr",
            "barandinho_webinstruct",
            "consistent",
        ),
        ("Cevap: 7.32 N.", r"7.32 \, \text{N}", "expr", "barandinho_webinstruct", "consistent"),
        (
            r"O halde cevap: \boxed{14.09\%}" + "\n\nNot: ... sayısal cevap gerekiyor.",
            r"14.09\%",
            "expr",
            "barandinho_webinstruct",
            "consistent",
        ),
        ("O halde cevap bu.", r"7.38 \times 10^{-8}", "expr", "barandinho_webinstruct", "unknown"),
        ("Cevap da mantıklı.\n\nSonuç: CF = 15.", "15", "int", "barandinho_dapo_math", "consistent"),
        ("nihai cevap 15.1 N'dir.", r"15.1 \, \text{N}", "expr", "barandinho_webinstruct", "consistent"),
        # Comma decimal + scientific notation must NOT be truncated at comma/dot
        ("Cevap: 6,30 × 10^3 V.", r"6.30 \times 10^{3} \, \text{V}", "expr", "barandinho_webinstruct", "consistent"),
        # "cevabı ..." completely removed -> NEVER contradiction
        ("Cevabı 12 olarak düşündüm ama sonra vazgeçtim.", "15", "int", "barandinho_dapo_math", "unknown"),
        # Prose-only \boxed{...} or empty/ellipsis \boxed{...} -> unknown, NOT contradiction
        (r"Not: \boxed{tamam} yazalım.", "15", "int", "barandinho_dapo_math", "unknown"),
        (r"Not: \boxed{...} ve \boxed{} yazalım.", "15", "int", "barandinho_dapo_math", "unknown"),
        # Contradiction MUST remain for clear numeric/expression mismatches
        (r"Son adımda \boxed{12} sonucuna ulaştım.", "15", "int", "barandinho_dapo_math", "contradiction"),
        (r"\boxed{12}", "15", "int", "barandinho_dapo_math", "contradiction"),
        ("Cevap: 12.", "15", "int", "barandinho_dapo_math", "contradiction"),
        ("Hesaplamayı bitirdik. Cevap: 12", "15", "int", "barandinho_dapo_math", "contradiction"),
        # Unmarked ending -> unknown (never treat arbitrary last number as answer)
        ("İlk adımda 3 ile 4'ü topladık ve 7 bulduk, ama burada durdum.", "15", "int", "barandinho_dapo_math", "unknown"),
        ("İşlemi yaptık ve sonuç çıkmadı.", "15", "int", "barandinho_dapo_math", "unknown"),
        ("Sadece düşünüyorum.", None, "int", "barandinho_dapo_math", "unknown"),
        # Choice letter only valid when answer_type == "choice"
        ("Cevap: B", "B", "choice", "barandinho_webinstruct", "consistent"),
        ("Cevap: A", "C", "choice", "barandinho_webinstruct", "contradiction"),
        ("Cevap: B", "15", "int", "barandinho_dapo_math", "unknown"),
        # Unparseable prose final -> unknown, NOT contradiction
        ("Cevap: 12.", "birincil yapı", "expr", "barandinho_webinstruct", "unknown"),
    ],
)
def test_check_consistency_three_states(
    reasoning: str,
    final_extracted: str | None,
    answer_type: str,
    source: str,
    expected: str,
) -> None:
    res = check_consistency(
        reasoning,
        final_extracted,
        answer_type=answer_type,
        source=source,
        rel_tol=0.01,
        tail_chars=1500,
    )
    assert res["status"] == expected


def test_check_consistency_only_scans_tail_window_and_avoids_substring_false_match() -> None:
    # "15" only in the distant prefix (>1500 chars back), tail has explicit \boxed{12} -> contradiction
    reasoning = "Erken tahmin 15 idi. " + ("ara işlem " * 200) + r"Sonunda \boxed{12}."
    res = check_consistency(reasoning, "15", answer_type="int", tail_chars=1500)
    assert res["status"] == "contradiction"

    # "1" must NOT spuriously match inside "15" in tail
    reasoning_sub = "Burada 15 sayısı geçti ve başka bir şey yok."
    res_sub = check_consistency(reasoning_sub, "1", answer_type="int", tail_chars=1500)
    assert res_sub["status"] == "unknown"
