"""Comprehensive TDD tests (>=50 cases) for Turkish answer extraction and comparison."""

from __future__ import annotations

import pytest

from bilgecot.answers import (
    answers_equal,
    extract_answer,
    normalize_number,
    parse_turkish_words_number,
)


# ---------------------------------------------------------------------------
# 1. Turkish number normalization (thousands, decimals, spaces, %, fractions, units)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "answer_type", "expected"),
    [
        ("12.000", None, 12000.0),
        ("1.234.567", None, 1234567.0),
        ("0,25", None, 0.25),
        ("1.234,5", None, 1234.5),
        ("12.345,67", None, 12345.67),
        ("24 000", None, 24000.0),
        ("1 250 000", None, 1250000.0),
        ("24 000,5", None, 24000.5),
        ("-42", None, -42.0),
        ("-3,75", None, -3.75),
        ("3/4", None, 0.75),
        ("-5/2", None, -2.5),
        (r"\frac{3}{4}", None, 0.75),
        (r"\dfrac{7}{8}", None, 0.875),
        ("%25", None, 25.0),
        ("25%", None, 25.0),
        ("%25", "percent", 25.0),
        ("%25", "ratio", 0.25),
        ("25%", "ratio", 0.25),
        ("%12,5", None, 12.5),
        ("150 TL", None, 150.0),
        ("1.250 TL", None, 1250.0),
        ("45,5 metre", None, 45.5),
        ("12 kg", None, 12.0),
        ("800 gram", None, 800.0),
        ("34 gün", None, 34.0),
        ("₺250", None, 250.0),
        ("$1,200", None, 1200.0),  # English comma-thousands from GSM8K gold
        ("1,200.5", None, 1200.5),  # English thousands + dot decimal
        ("0.75", None, 0.75),
        ("3.14159", None, 3.14159),
    ],
)
def test_normalize_number_variants(
    raw: str, answer_type: str | None, expected: float
) -> None:
    val = normalize_number(raw, answer_type=answer_type)
    assert val is not None
    assert val == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("yarım", 0.5),
        ("çeyrek", 0.25),
        ("üç buçuk", 3.5),
        ("iki buçuk", 2.5),
        ("elli beş", 55.0),
        ("yüz yirmi dört", 124.0),
        ("iki bin üç yüz", 2300.0),
        ("sıfır", 0.0),
        ("üçte bir", 1.0 / 3.0),
        ("beşte iki", 0.4),
    ],
)
def test_turkish_word_numbers(phrase: str, expected: float) -> None:
    val = parse_turkish_words_number(phrase)
    assert val is not None
    assert val == pytest.approx(expected, rel=1e-6)
    assert normalize_number(phrase) == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# 2. Trap inputs (time formats, algebraic variables, non-numbers)
# ---------------------------------------------------------------------------


def test_time_format_is_not_misparsed_as_plain_number() -> None:
    assert normalize_number("09:15") is None
    assert normalize_number("16:35") is None


def test_algebraic_variable_is_not_plain_number() -> None:
    assert normalize_number("3x") is None
    assert normalize_number("2x + 5") is None


def test_extract_answer_ignores_time_when_finding_last_number() -> None:
    text = "Saat 09:15'te yola çıktı ve 45 dakika sonra vardı. Toplam 12 km yürüdü."
    assert extract_answer(text) == "12"


def test_extract_answer_ignores_variable_3x_when_finding_last_number() -> None:
    text = "Denklemi kurarsak 3x = 18 olur, buradan x = 6 bulunur."
    assert extract_answer(text) == "6"


def test_extract_answer_handles_chained_equality() -> None:
    text = "Toplam kalem sayısı: 4 * 3 + 2 * 5 + 7 = 12 + 10 + 7 = 29."
    assert extract_answer(text) == "29"


# ---------------------------------------------------------------------------
# 3. Extraction priority: \boxed -> Cevap/Sonuç/Yanıt -> post-</think> -> last number
# ---------------------------------------------------------------------------


def test_extract_priority_boxed_wins_over_everything() -> None:
    text = "Cevap: 10\nAslında tekrar hesapladım: \\boxed{29} kalem. (Kontrol: 30 - 1)"
    assert extract_answer(text) == "29"


def test_extract_boxed_with_nested_braces() -> None:
    text = r"Sonuç olarak \boxed{\frac{3}{4}} elde edilir."
    assert extract_answer(text) == r"\frac{3}{4}"


def test_extract_boxed_takes_last_boxed_after_think() -> None:
    text = r"<think>İlk deneme \boxed{10} yanlış.</think>\n\nDoğru sonuç \boxed{42}."
    assert extract_answer(text) == "42"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Adım 1: 5+7=12.\nCevap: 12 TL", "12 TL"),
        ("Çözüm bitti.\nSonuç: 1.250", "1.250"),
        ("Hesap tamamlandı.\nYanıt: 0,25", "0,25"),
        ("İlk tahmin Cevap: 10\nDüzeltme:\nCevap: 34", "34"),
        ("Toplam 48 + 24 = 72.\n#### 72", "72"),
    ],
)
def test_extract_priority_cevap_sonuc_yanit_lines(text: str, expected: str) -> None:
    assert extract_answer(text) == expected


def test_extract_priority_after_think_tag_preferred() -> None:
    text = "<think>Ara hesap 999 değil 34 olmalı.</think>\n\nBu yıl toplam 34 gün izni vardır."
    assert extract_answer(text) == "34"


def test_extract_spaced_thousands_from_prose() -> None:
    text = "Toplam gelir 24 000 TL olarak hesaplanır."
    assert extract_answer(text) == "24 000"


def test_extract_choice_letter() -> None:
    assert extract_answer("Doğru cevap C şıkkıdır.", answer_type="choice") == "C"
    assert extract_answer("Cevap: (D)", answer_type="choice") == "D"
    assert extract_answer(r"\boxed{B}", answer_type="choice") == "B"
    assert extract_answer("Seçenek A) 12, B) 15. Dolayısıyla yanıt E.", answer_type="choice") == "E"


def test_extract_time_answer() -> None:
    text = "Film 16.20'de biter, çeyrek saat sonra 16.35 olur.\nCevap: 16.35"
    assert extract_answer(text, answer_type="time") == "16.35"
    text2 = "Eve saat 09:15'te vardı."
    assert extract_answer(text2, answer_type="time") == "09:15"


def test_extract_empty_or_unextractable_returns_none() -> None:
    assert extract_answer("Bu soruyu çözemedim.") is None
    assert extract_answer("") is None


@pytest.mark.parametrize(
    ("text", "expected_extracted", "gold"),
    [
        ("Hesap: 68 / 3 = 22.67.\nCevap: 22.67 (yaklaşık olarak)", "22.67", "22.67"),
        ("Sonuç: 22,67 (yuvarlanmış değer 23)", "22,67", "22.67"),
        ("Yanıt: 1.250 TL (toplam 5 taksit)", "1.250", "1250"),
        ("Cevap: yaklaşık 45,5 metre (46 m)", "45,5", "45.5"),
        ("Cevap: 24 000 TL (yıllık 12 ay)", "24 000", "24000"),
        ("Cevap: 15 + 3 = 18", "18", "18"),
        ("Sonuç: 4 * 3 + 2 * 5 + 7 = 22 + 7 = 29", "29", "29"),
        ("Cevap: 68 / 3 = 22.67 (yaklaşık olarak)", "22.67", "22.67"),
        ("Cevap: (yaklaşık) 42", "42", "42"),
        ("Yanıt: toplam 18 kalem kalır", "18", "18"),
        (r"Sonuç olarak \boxed{Cevap: 126}", "126", "126"),
        ("Çözüm bitti.\nCevap: Cevap: 126", "126", "126"),
        ("Hesap tamam.\nCevap: 83**", "83", "83"),
        ("Adım 1: **Cevap:** **126**.", "126", "126"),
        ("Toplam süre 9 × 4 = 36 saat.\n\nCevap: <cevap>", "36", "36"),
        ("Önce 9 × 4 = 36 saat (24 saatten fazla).\n\nCevap: <cevap>", "36", "36"),
        (r"Bulunan değer \boxed{42}." + "\n\nCevap: <cevap>", "42", "42"),
    ],
)
def test_extract_marker_line_falls_back_to_first_number(
    text: str, expected_extracted: str, gold: str
) -> None:
    pred = extract_answer(text)
    assert pred == expected_extracted
    assert answers_equal(pred, gold) is True


def test_extract_expr_preserves_closed_intervals_and_factorials() -> None:
    pred_interval = extract_answer("Sonuç:\nCevap: [-2, 7]", answer_type="expr")
    assert pred_interval == "[-2, 7]"
    assert answers_equal(pred_interval, r"x \in [-2,7]", answer_type="expr") is True

    assert extract_answer(r"Çözüm: \boxed{[1,3]}", answer_type="expr") == "[1,3]"
    assert extract_answer(r"Toplam \boxed{5!}", answer_type="expr") == "5!"
    assert answers_equal("5!", "120", answer_type="expr") is True
    # <cevap> placeholder must remain invalid
    assert extract_answer("Cevap: <cevap>", answer_type="expr") is None


# ---------------------------------------------------------------------------
# 4. Equality checking (numeric tol, fraction<->decimal, choice, time, sympy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pred", "gold", "answer_type", "expected"),
    [
        ("12.000", "12000", "int", True),
        ("24 000 TL", "24000", "int", True),
        ("0,25", "1/4", "float", True),
        ("3/4", "0,75", "frac", True),
        (r"\frac{3}{4}", "0.75", "frac", True),
        ("1.234,5 metre", "1234.5", "float", True),
        ("üç buçuk", "3.5", "float", True),
        ("yarım", "1/2", "frac", True),
        ("%25", "25", "percent", True),
        ("%25", "0.25", "ratio", True),
        ("1.0000001", "1.0", "float", True),  # within rel_tol 1e-6
        ("1.01", "1.0", "float", False),
        ("C", "c", "choice", True),
        ("(B)", "B", "choice", True),
        ("A", "D", "choice", False),
        ("16.35", "16:35", "time", True),
        ("09:15", "9:15", "time", True),
        ("16:35", "16:40", "time", False),
        ("2*x + 3*x", "5*x", "expr", True),
        ("2x + 3x", "5x", "expr", True),
        (r"\frac{\sqrt{8}}{2}", r"\sqrt{2}", "expr", True),
        (r"\left(3, \frac{\pi}{2}\right)", r"(3, \pi/2)", "expr", True),
        ("3x + 1", "3x + 2", "expr", False),
        ("x = 5", "5", "expr", True),
        ("90", r"90^\circ", "expr", True),
        ("9 cm^2", "9", "expr", True),
        (r"\sqrt{117}", r"3\sqrt{13}", "expr", True),
        ("4.67", r"\frac{14}{3}", "expr", False),
        (r"3\sqrt{14}", r"3 \sqrt{5}", "expr", False),
        ("(3/5, 8/3)", "(3/5, 8/3]", "expr", False),
        ("326,5", "326.5", "expr", True),
        ("(5, ∞)", r"(5,\infty)", "expr", True),
        ("(C) Düzlem", r"\text{(C)}", "expr", True),
        ("doğu", r"\text{east}", "expr", True),
        ("batı", r"\text{west}", "expr", True),
        ("kuzey", "north", "expr", True),
        ("güney", "south", "expr", True),
        ("elips", r"\text{ellipse}", "expr", True),
        ("çember", r"\text{circle}", "expr", True),
        ("parabol", r"\text{parabola}", "expr", True),
        ("hiperbol", r"\text{hyperbola}", "expr", True),
        ("doğu", r"\text{west}", "expr", False),
        ("%10", "10", "expr", True),
        ("58500", "58,500", "expr", True),
        ("1, -2", "-2,1", "expr", True),
        ("1.250", "1250", "expr", True),
        ("3 ve 5", "3, 5", "expr", True),
        ("(1, -2)", "(-2, 1)", "expr", False),  # ordered tuple must NOT match swapped
        (None, "42", "int", False),
    ],
)
def test_answers_equal_cases(
    pred: str | None, gold: str, answer_type: str | None, expected: bool
) -> None:
    assert answers_equal(pred, gold, answer_type=answer_type) is expected


@pytest.mark.parametrize(
    ("pred", "gold", "answer_type", "source", "rel_tol", "expected"),
    [
        # Required WebInstruct float/expr tolerant comparisons (rel_tol=0.01)
        ("13.33 m", r"\dfrac{40}{3} \text{ m}", "float", "barandinho_webinstruct", 0.01, True),
        (r"\dfrac{40}{3} \text{ m}", "13.33 m", "expr", "barandinho_webinstruct", 0.01, True),
        ("-4.34e-18 J", r"-4.35 \times 10^{-18} J", "float", "barandinho_webinstruct", 0.01, True),
        (r"-4.35 \times 10^{-18} \text{ J}", "-4.34e-18 J", "expr", "barandinho_webinstruct", 0.01, True),
        ("350 K", "341.7 K", "float", "barandinho_webinstruct", 0.01, False),
        ("-137.45 J/Kmol", r"-137.5 \text{ J/(K}\cdot\text{mol)}", "float", "barandinho_webinstruct", 0.01, True),
        ("1.98 X 10^22 electrons", r"1.97 \times 10^{22}", "float", "barandinho_webinstruct", 0.01, True),
        ("$29,571.12", "29571.1", "float", "barandinho_webinstruct", 0.01, True),
        ("18 ^oC", r"18^\circ\text{C}", "float", "barandinho_webinstruct", 0.01, True),
        # Tiny opposite-sign scientific numbers must NOT falsely match via abs_tol
        ("-4.34e-18 J", "+4.34e-18 J", "float", "barandinho_webinstruct", 0.01, False),
        # Tuple/coordinate expressions must not crash parse_physical_quantity
        ("(1, 2)", "(1, 2)", "expr", "barandinho_webinstruct", 0.01, True),
        ("(1, 2)", "(1, 3)", "expr", "barandinho_webinstruct", 0.01, False),
        # WebInstruct int and percentage also use tolerant/unit-stripped path
        ("1730 J", r"1730 \text{ J}", "int", "barandinho_webinstruct", 0.01, True),
        (r"1730 \text{ J}", "1730 J", "int", "barandinho_webinstruct", 0.01, True),
        ("$96,000", "96,000", "int", "barandinho_webinstruct", 0.01, True),
        ("96.000", "$96,000", "int", "barandinho_webinstruct", 0.01, True),
        ("1400 N", r"1.4 \times 10^{3} \, \text{N}", "int", "barandinho_webinstruct", 0.01, True),
        ("59°", r"59^\circ", "int", "barandinho_webinstruct", 0.01, True),
        ("12.5%", "12.5", "percentage", "barandinho_webinstruct", 0.01, True),
        ("12,5%", "12.5%", "percentage", "barandinho_webinstruct", 0.01, True),
        # English-locale WebInstruct gold ('.' decimal, ',' thousands) + ambiguous pred dual reading
        ("9.22", "9.217", "float", "barandinho_webinstruct", 0.01, True),
        ("9,22", "9.217", "float", "barandinho_webinstruct", 0.01, True),
        ("1.5 kg", "1.500 kg", "float", "barandinho_webinstruct", 0.01, True),
        ("1,5 kg", "1.500 kg", "float", "barandinho_webinstruct", 0.01, True),
        ("2.35 m/s", "2.345 m/s", "float", "barandinho_webinstruct", 0.01, True),
        ("2,35 m/s", "2.345 m/s", "float", "barandinho_webinstruct", 0.01, True),
        ("350 K", "341.7 K", "float", "barandinho_webinstruct", 0.01, False),
        # Round 6: valid physical units MUST stay True
        (r"1730 \text{ J}", "1730 J", "float", "barandinho_webinstruct", 0.01, True),
        ("-137.45 J/(K*mol)", r"-137.45 \text{ J/(K}\cdot\text{mol)}", "float", "barandinho_webinstruct", 0.01, True),
        (r"3.84 \times 10^{15} s^{-1}", "3.8e15 s^(-1)", "float", "barandinho_webinstruct", 0.01, True),
        ("148 m/s^2", "148.1 m/s^2", "float", "barandinho_webinstruct", 0.01, True),
        ("1.2 m/s^2", r"1.20 \text{ m/s}^2", "float", "barandinho_webinstruct", 0.01, True),
        (r"5.62 \times 10^{-3} \, \mathrm{M}", "0.00563 M", "float", "barandinho_webinstruct", 0.01, True),
        (r"6.03 \times 10^{5}\ \text{N/C}", "6.02e5 N/C", "float", "barandinho_webinstruct", 0.01, True),
        (r"24.5\,\mu\text{C}", "24.4 μC", "float", "barandinho_webinstruct", 0.01, True),
        (r"18.62 \text{ gün}", "18.6 days", "float", "barandinho_webinstruct", 0.01, True),
        (r"7.80\,\text{C}", "7.8000096 C", "float", "barandinho_webinstruct", 0.01, True),
        (r"2.86 \times 10^{4} \text{ mol}", r"$2.85 \times 10^4$ moles", "float", "barandinho_webinstruct", 0.01, True),
        # Round 6: algebraic expressions / equations MUST NOT strip trailing math as units (all False!)
        ("2 x^3 - 1", "2 x^2 + 3", "expr", "barandinho_webinstruct", 0.01, False),
        (r"3\cos(x)", r"3\sin(x)", "expr", "barandinho_webinstruct", 0.01, False),
        ("10", "10 x + 5", "expr", "barandinho_webinstruct", 0.01, False),
        ("4", "4n+1", "expr", "barandinho_webinstruct", 0.01, False),
        ("2", "2kq/d^2", "expr", "barandinho_webinstruct", 0.01, False),
        ("4.9", "4.9t^2 + 12t - 1.8 = 0", "expr", "barandinho_webinstruct", 0.01, False),
        # Round 6: unit conflicts when BOTH sides have recognized different units -> False
        ("3 s", "3 m", "float", "barandinho_webinstruct", 0.01, False),
        ("10 kg", "10 m", "float", "barandinho_webinstruct", 0.01, False),
        ("25 J", "25 N", "float", "barandinho_webinstruct", 0.01, False),
        # When one side lacks a unit, existing tolerant behavior remains True
        ("3", "3 m", "float", "barandinho_webinstruct", 0.01, True),
        # DAPO math keeps EXACT equality even for expr/float/int
        ("13.33", r"\dfrac{40}{3}", "expr", "barandinho_dapo_math", 0.01, False),
        ("13.33", r"\dfrac{40}{3}", "float", "barandinho_dapo_math", 0.01, False),
        ("100", "101", "int", "barandinho_dapo_math", 0.01, False),
    ],
)
def test_compare_answers_webinstruct_tolerant_vs_exact(
    pred: str,
    gold: str,
    answer_type: str,
    source: str,
    rel_tol: float,
    expected: bool,
) -> None:
    from bilgecot.answers import compare_answers

    assert (
        compare_answers(
            pred,
            gold,
            answer_type=answer_type,
            source=source,
            rel_tol=rel_tol,
        )
        is expected
    )


def test_parse_physical_quantity_number_locale_en_vs_tr() -> None:
    from bilgecot.answers import parse_physical_quantity

    # English locale: "." is decimal, "," is thousands
    assert parse_physical_quantity("9.217", number_locale="en") == pytest.approx(9.217)
    assert parse_physical_quantity("1.500 kg", number_locale="en") == pytest.approx(1.5)
    assert parse_physical_quantity("2.345 m/s", number_locale="en") == pytest.approx(2.345)
    assert parse_physical_quantity("$96,000", number_locale="en") == pytest.approx(96000.0)

    # Turkish locale (default): "." is thousands, "," is decimal
    assert parse_physical_quantity("12.000", number_locale="tr") == pytest.approx(12000.0)
    assert parse_physical_quantity("2,345 m/s", number_locale="tr") == pytest.approx(2.345)

    # Algebraic/equation strings must return None from parse_physical_quantity
    for expr in (
        "2 x^3 - 1",
        r"3\cos(x)",
        "10 x + 5",
        "4n+1",
        "2kq/d^2",
        "4.9t^2 + 12t - 1.8 = 0",
        "A -> B",
        r"x \rightarrow 0",
    ):
        assert parse_physical_quantity(expr, number_locale="en") is None
        assert parse_physical_quantity(expr, number_locale="tr") is None
