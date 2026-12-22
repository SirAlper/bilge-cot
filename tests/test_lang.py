"""TDD tests for Turkish language ratio metric (lang.py)."""

from __future__ import annotations

import pytest

from bilgecot.lang import analyze_turkish_ratio, mask_non_prose, turkish_ratio


def test_mask_non_prose_strips_latex_code_and_numbers() -> None:
    raw = (
        "Önce denklemi kuralım: $3x + 5 = 20$.\n"
        "```python\ndef solve():\n    return 5\n```\n"
        "Buradan \\(\\frac{15}{3} = 5\\) bulunur."
    )
    cleaned = mask_non_prose(raw)
    assert "def solve" not in cleaned
    assert "\\frac" not in cleaned
    assert "3x + 5" not in cleaned
    assert "Önce denklemi kuralım" in cleaned
    assert "bulunur" in cleaned


def test_pure_turkish_math_reasoning_scores_high() -> None:
    text = (
        "Ayşe 4 arkadaşına üçer kalem verdiği için $4 \\times 3 = 12$ kalem vermiştir. "
        "Diğer 2 arkadaşına beşer kalem verdiği için $2 \\times 5 = 10$ kalem daha vermiştir. "
        "Elinde 7 kalem kaldığına göre başlangıçta toplam $12 + 10 + 7 = 29$ kalemi vardı. "
        "Sonuç olarak doğru cevap 29 bulunur."
    )
    ratio = turkish_ratio(text)
    assert ratio >= 0.95


def test_math_heavy_short_turkish_steps_not_falsely_rejected() -> None:
    text = (
        "Toplam fiyat: $120 + 45 = 165$ TL.\n"
        "İndirim tutarı: $165 \\times 0.2 = 33$ TL.\n"
        "Ödenecek tutar: $165 - 33 = 132$ TL olur.\n"
        "Cevap: 132"
    )
    res = analyze_turkish_ratio(text)
    assert res["tr_ratio"] >= 0.95


def test_pure_english_reasoning_scores_low() -> None:
    text = (
        "First, let us calculate the total number of pencils given away. "
        "She gave three pencils each to four friends, which is twelve pencils. "
        "Then she gave five pencils each to two more friends, making ten pencils. "
        "Adding the seven remaining pencils gives twenty-nine in total."
    )
    assert turkish_ratio(text) <= 0.1


def test_mixed_turkish_and_english_scores_intermediate() -> None:
    text = (
        "Önce toplam kalem sayısını adım adım hesaplayalım. "
        "Dört arkadaşına üçer kalem verince on iki kalem eder. "
        "Wait, let me double check the remaining calculation carefully in English. "
        "Therefore the final answer must be twenty-nine pencils altogether."
    )
    ratio = turkish_ratio(text)
    assert 0.35 <= ratio <= 0.65


def test_chinese_leak_is_detected() -> None:
    text = (
        "Bu problemi çözmek için önce toplam sayıyı bulalım. "
        "让我仔细检查一下这个数学计算是否正确。 "
        "Sonuç olarak cevabımız 42 olarak bulunur."
    )
    res = analyze_turkish_ratio(text)
    assert res["tr_ratio"] < 0.85
    assert len(res["non_tr_sentences"]) >= 1


def test_pure_formula_without_prose_returns_one() -> None:
    text = "$$3x + 5 = 20 \\implies x = 5$$"
    res = analyze_turkish_ratio(text)
    assert res["total_sentences"] == 0
    assert res["tr_ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "line",
    [
        "cos α x E b",
        "tan37 sin37 cos37",
        "mod mod mod",
        "lim log ln max min x y",
    ],
)
def test_formula_lines_excluded_from_sentence_count(line: str) -> None:
    res = analyze_turkish_ratio(line)
    assert res["total_sentences"] == 0
    assert res["tr_sentences"] == 0
    assert res["non_tr_sentences"] == []


@pytest.mark.parametrize(
    "line",
    [
        "But let's double-check the chain length",
        "And we have an example achieving",
    ],
)
def test_english_prose_lines_flagged_foreign(line: str) -> None:
    res = analyze_turkish_ratio(line)
    assert res["total_sentences"] == 1
    assert res["tr_sentences"] == 0
    assert len(res["non_tr_sentences"]) == 1


def test_short_turkish_answer_line_not_foreign_and_non_latin_always_foreign() -> None:
    tr_res = analyze_turkish_ratio("O halde cevap 15.")
    assert tr_res["total_sentences"] == 1
    assert tr_res["tr_sentences"] == 1
    assert tr_res["non_tr_sentences"] == []

    # CJK / Cyrillic / Arabic ALWAYS counted as foreign even with <2 real words
    for foreign in ("设", "ответ", "الجواب"):
        f_res = analyze_turkish_ratio(foreign)
        assert f_res["total_sentences"] == 1
        assert f_res["tr_sentences"] == 0
        assert len(f_res["non_tr_sentences"]) == 1
