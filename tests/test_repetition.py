"""Unit tests for Faz 4 repetition filter (src/bilgecot/data/repetition.py)."""

from __future__ import annotations

import pytest

from bilgecot.data.repetition import (
    check_repetition,
    max_paragraph_repeat_count,
    ngram_repeat_ratio,
)


def test_ngram_repeat_ratio_distinguishes_clean_vs_looping_text() -> None:
    clean = (
        "Önce verilen değerleri dikkatlice listeleyelim ve denklemi kuralım. "
        "İkinci adımda her iki tarafı üçe bölerek bilinmeyen değişkeni yalnız bırakalım. "
        "Bulduğumuz sonucu başlangıçtaki ifadede yerine koyarak doğruluğunu kontrol edelim."
    )
    assert ngram_repeat_ratio(clean, n=4) < 0.05

    loop = " ".join(["bu yüzden sonuç aynıdır"] * 20)
    assert ngram_repeat_ratio(loop, n=4) > 0.30

    # Short text shorter than n-gram size -> 0.0
    assert ngram_repeat_ratio("kısa metin", n=4) == 0.0


def test_max_paragraph_repeat_count_respects_min_chars() -> None:
    long_para = "Bu adım her seferinde birebir aynı uzunlukta tekrar edilen gereksiz bir paragraftır."
    assert len(long_para) >= 40
    text_rep3 = f"Başlangıç.\n\n{long_para}\n\n{long_para}\n\n{long_para}\n\nBitiş."
    assert max_paragraph_repeat_count(text_rep3, min_chars=40) == 3

    text_rep2 = f"{long_para}\n\n{long_para}"
    assert max_paragraph_repeat_count(text_rep2, min_chars=40) == 2

    # Short repeated paragraphs (<40 chars) are ignored
    short_para = "Tamam, devam edelim."
    assert len(short_para) < 40
    assert max_paragraph_repeat_count("\n\n".join([short_para] * 5), min_chars=40) == 0


def test_check_repetition_thresholds_from_config() -> None:
    cfg = {
        "ngram_size": 4,
        "max_ngram_repeat_ratio": 0.30,
        "min_paragraph_chars": 40,
        "max_paragraph_repeats": 3,
    }
    clean = (
        "Verilen üçgenin kenar uzunlukları sırasıyla üç, dört ve beş birimdir. "
        "Pisagor teoremini kullanarak bunun dik üçgen olduğunu doğrulayabiliriz. "
        "Dolayısıyla alan hesabı taban çarpı yükseklik bölü iki formülünden altı çıkar."
    )
    res_ok = check_repetition(clean, cfg)
    assert res_ok["passed"] is True
    assert res_ok["reason"] is None

    res_ng = check_repetition(" ".join(["tekrar eden dört kelimelik öbek"] * 15), cfg)
    assert res_ng["passed"] is False
    assert res_ng["reason"] == "repetition_ngram"
    assert res_ng["ngram_repeat_ratio"] > 0.30

    p = "Aynı uzun paragraf sürekli yeniden yazılıyor ve hiçbir yeni bilgi eklemiyor."
    filler = " ".join(f"benzersiz_kelime_{i}" for i in range(180))
    res_p = check_repetition(f"{filler}\n\n{p}\n\n{p}\n\n{p}", cfg)
    assert res_p["passed"] is False
    assert res_p["reason"] == "repetition_paragraph"
    assert res_p["max_paragraph_repeats"] >= 3
