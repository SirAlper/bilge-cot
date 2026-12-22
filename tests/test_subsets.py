"""TDD tests for Faz 5 free-path subset builder (src/bilgecot/data/subsets.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from bilgecot.chat_template import render_chat, tokenize_and_mask
from bilgecot.data.subsets import (
    build_all_subsets,
    filter_eligible_traces,
    load_subsets_config,
    match_trans_to_all,
    render_subsets_report_md,
)


def _make_trace(
    tid: str,
    qid: str,
    *,
    domain: str = "math",
    bucket: str = "medium",
    total_tokens: int = 1500,
    answer_type: str = "int",
    difficulty: float = 0.5,
    easy: bool | None = False,
    consistency: str = "consistent",
    source: str = "barandinho_dapo_math",
    boxed: bool = True,
    user_text: str | None = None,
) -> dict:
    if user_text is not None:
        q = user_text
    elif answer_type == "choice":
        q = f"Soru {qid}: 12 + 25 kaçtır?\nA. 35\nB. 37\nC. 39\nD. 41"
    else:
        q = f"Soru {qid}: 12 + 25 kaçtır?"
    final_ans = r"Sonuç \boxed{37}." if boxed else "Sonuç 37."
    think_tok = max(100, total_tokens - 200)
    ans_tok = max(20, total_tokens - think_tok - 20)
    return {
        "id": tid,
        "question_id": qid,
        "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"<think>\nAdım adım çözüm için {qid}.\n</think>\n\n{final_ans}"},
        ],
        "think_tokens": think_tok,
        "answer_tokens": ans_tok,
        "total_tokens": total_tokens,
        "length_bucket": bucket,
        "tr_ratio": 1.0,
        "consistency": consistency,
        "domain": domain,
        "answer_type": answer_type,
        "difficulty": difficulty,
        "easy": easy,
        "source": source,
        "license": "apache-2.0",
    }


def _make_synthetic_pools(scale: int = 1) -> tuple[list[dict], list[dict], list[dict]]:
    """Build compact synthetic sft_all, sft_trans, sft_val covering every stratum cleanly."""
    sft_all: list[dict] = []
    idx = 0
    for dom in ("math", "science"):
        src = "barandinho_dapo_math" if dom == "math" else "barandinho_webinstruct"
        for bkt, tok in (("short", 600), ("medium", 1500), ("long", 3000)):
            for is_ch in (True, False):
                count = 40 * scale if is_ch else 100 * scale
                for j in range(count):
                    idx += 1
                    qid = f"all:{dom}:{bkt}:{int(is_ch)}:{j}"
                    at = "choice" if is_ch else (["int", "float", "expr"][j % 3])
                    diff = [0.4, 0.55, 0.7][j % 3]
                    sft_all.append(
                        _make_trace(
                            f"{qid}#g0",
                            qid,
                            domain=dom,
                            bucket=bkt,
                            total_tokens=tok + (j % 30),
                            answer_type=at,
                            difficulty=diff,
                            source=src,
                        )
                    )
                    # Add a second trace for some questions to verify 1-trace-per-question rule
                    if j % 5 == 0:
                        sft_all.append(
                            _make_trace(
                                f"{qid}#g1",
                                qid,
                                domain=dom,
                                bucket=bkt,
                                total_tokens=tok + (j % 30) + 5,
                                answer_type=at,
                                difficulty=diff,
                                source=src,
                            )
                        )

    sft_trans: list[dict] = []
    for bkt, tok in (("medium", 1500), ("long", 3000)):
        for is_ch in (True, False):
            count = 12 * scale if is_ch else 80 * scale
            for j in range(count):
                qid = f"trans:{bkt}:{int(is_ch)}:{j}"
                at = "choice" if is_ch else (["int", "frac", "expr"][j % 3])
                sft_trans.append(
                    _make_trace(
                        f"{qid}#g0",
                        qid,
                        domain="math",
                        bucket=bkt,
                        total_tokens=tok + (j % 25),
                        answer_type=at,
                        difficulty=0.5,
                        easy=None,
                        source="openthoughts_tr_18k",
                    )
                )

    sft_val: list[dict] = []
    for dom in ("math", "science"):
        for bkt, tok in (("medium", 1500), ("long", 3000)):
            for is_ch in (True, False):
                count = 2 if is_ch else 8
                for j in range(count):
                    qid = f"val:{dom}:{bkt}:{int(is_ch)}:{j}"
                    at = "choice" if is_ch else "int"
                    sft_val.append(
                        _make_trace(
                            f"{qid}#g0",
                            qid,
                            domain=dom,
                            bucket=bkt,
                            total_tokens=tok,
                            answer_type=at,
                            source="barandinho_webinstruct",
                        )
                    )
    return sft_all, sft_trans, sft_val


def _small_cfg() -> dict:
    cfg = load_subsets_config("configs/subsets.yaml")
    cfg = json.loads(json.dumps(cfg))
    cfg["sizes"] = {
        "s2k_mid": 200,
        "s1k_mid": 100,
        "s1k_mix_total": 100,
        "s1k_mix_short": 50,
        "s1k_mix_mid": 50,
        "s1k_trans": 100,
        "s1k_match": 100,
        "val_200": 40,
        "smoke_64": 16,
    }
    return cfg


def test_eligibility_filters_easy_consistency_boxed_domain_and_turkish_figures() -> None:
    cfg = load_subsets_config("configs/subsets.yaml")
    recs = [
        _make_trace("ok_false", "q1", easy=False, consistency="consistent", boxed=True, domain="math"),
        _make_trace("ok_none", "q2", easy=None, consistency="consistent", boxed=True, domain="science"),
        _make_trace("bad_easy", "q3", easy=True),
        _make_trace("bad_cons", "q4", consistency="unknown"),
        _make_trace("bad_nobox", "q5", boxed=False),
        _make_trace("bad_dom", "q6", domain="code"),
        _make_trace("bad_asy", "q7", user_text="Çözün: [asy]draw((0,0)--(1,1));[/asy]"),
        _make_trace("bad_grafik_upper", "q8", user_text="Bu fonksiyonun GRAFİĞİNİ ÇİZİN."),
        _make_trace("bad_sekil_upper", "q9", user_text="AŞAĞIDAKİ ŞEKİLDEKİ açıyı bulun."),
        _make_trace("bad_tablo", "q10", user_text="Yukarıdaki tabloya göre değer kaçtır?"),
        _make_trace("bad_sekilde_gost", "q11", user_text="Şekilde gösterilen üçgenin alanı kaçtır?"),
        _make_trace("bad_over4k", "q12", total_tokens=4097, bucket="over_limit"),
    ]
    kept, stats = filter_eligible_traces(recs, cfg["eligibility"], max_total_tokens=cfg["max_total_tokens"])
    assert [r["id"] for r in kept] == ["ok_false", "ok_none"]
    assert stats["dropped"]["easy_true"] == 1
    assert stats["dropped"]["consistency"] == 1
    assert stats["dropped"]["no_boxed"] == 1
    assert stats["dropped"]["domain"] == 1
    assert stats["dropped"]["figure"] == 5
    assert stats["dropped"]["over_max_tokens"] == 1


def test_subsets_nesting_uniqueness_ratios_val_disjoint_and_determinism() -> None:
    cfg = _small_cfg()
    sft_all, sft_trans, sft_val = _make_synthetic_pools(scale=1)

    res1 = build_all_subsets(sft_all, sft_trans, sft_val, cfg)
    res2 = build_all_subsets(sft_all, sft_trans, sft_val, cfg)
    subsets = res1["subsets"]

    # Byte-identical determinism
    for name in subsets:
        b1 = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in subsets[name])
        b2 = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in res2["subsets"][name])
        assert b1 == b2, f"Non-deterministic subset {name}"

    # Expected sizes (val-200 allowed to take fewer when stratum is insufficient)
    assert len(subsets["S2K-mid"]) == 200
    assert len(subsets["S1K-mid"]) == 100
    assert len(subsets["S1K-mix"]) == 100
    assert len(subsets["S1K-trans"]) == 100
    assert len(subsets["S1K-match"]) == 100
    assert len(subsets["smoke-64"]) == 16
    assert 0 < len(subsets["val-200"]) <= 40

    # Question uniqueness within every subset & total_tokens <= 4096
    for name, rows in subsets.items():
        qids = [r["question_id"] for r in rows]
        assert len(qids) == len(set(qids)), f"Duplicate question_id in {name}"
        assert all(r["total_tokens"] <= 4096 for r in rows), f"Over 4096 in {name}"

    # Nesting invariants (exact trace IDs!)
    s2k_ids = {r["id"] for r in subsets["S2K-mid"]}
    s1k_mid_ids = {r["id"] for r in subsets["S1K-mid"]}
    s1k_mid_qids = {r["question_id"] for r in subsets["S1K-mid"]}
    assert s1k_mid_ids.issubset(s2k_ids)

    mix_mid = [r for r in subsets["S1K-mix"] if r["length_bucket"] in {"medium", "long"}]
    mix_short = [r for r in subsets["S1K-mix"] if r["length_bucket"] == "short"]
    assert len(mix_mid) == 50
    assert len(mix_short) == 50
    assert {r["id"] for r in mix_mid}.issubset(s1k_mid_ids)
    assert {r["question_id"] for r in mix_short}.isdisjoint(s1k_mid_qids)

    # smoke-64 strictly inside S1K-mix short half and all < 1000 tokens
    mix_short_ids = {r["id"] for r in mix_short}
    assert {r["id"] for r in subsets["smoke-64"]}.issubset(mix_short_ids)
    assert all(r["total_tokens"] < 1000 for r in subsets["smoke-64"])

    # Exact ratios on S2K-mid (200): 57/43 bucket, 60/40 domain, 10% choice
    s2k = subsets["S2K-mid"]
    assert sum(1 for r in s2k if r["length_bucket"] == "medium") == 114
    assert sum(1 for r in s2k if r["length_bucket"] == "long") == 86
    assert sum(1 for r in s2k if r["domain"] == "math") == 120
    assert sum(1 for r in s2k if r["domain"] == "science") == 80
    assert sum(1 for r in s2k if r["answer_type"] == "choice") == 20

    # Exact ratios on S1K-mid (100) and S1K-mix short half (50) and S1K-trans (100)
    s1k = subsets["S1K-mid"]
    assert sum(1 for r in s1k if r["length_bucket"] == "medium") == 57
    assert sum(1 for r in s1k if r["length_bucket"] == "long") == 43
    assert sum(1 for r in s1k if r["domain"] == "math") == 60
    assert sum(1 for r in s1k if r["domain"] == "science") == 40
    assert sum(1 for r in s1k if r["answer_type"] == "choice") == 10

    assert sum(1 for r in mix_short if r["domain"] == "math") == 30
    assert sum(1 for r in mix_short if r["domain"] == "science") == 20
    assert sum(1 for r in mix_short if r["answer_type"] == "choice") == 5

    st = subsets["S1K-trans"]
    assert sum(1 for r in st if r["length_bucket"] == "medium") == 57
    assert sum(1 for r in st if r["length_bucket"] == "long") == 43
    assert sum(1 for r in st if r["answer_type"] == "choice") == 10

    # S1K-match is math-only, exact 1-1 pairs recorded
    sm = subsets["S1K-match"]
    assert all(r["domain"] == "math" for r in sm)
    pairs = res1["match_pairs"]
    assert len(pairs) == 100
    assert all(p["token_diff"] <= 300 for p in pairs)

    # Zero overlap between val-200 and every training subset
    val_qids = {r["question_id"] for r in subsets["val-200"]}
    for train_name in ("S2K-mid", "S1K-mid", "S1K-mix", "S1K-trans", "S1K-match", "smoke-64"):
        assert val_qids.isdisjoint({r["question_id"] for r in subsets[train_name]})

    # Every subset record passes render_chat + tokenize_and_mask cleanly
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("models/bilge-9b-tokenizer-plain")
    for name, rows in subsets.items():
        sample = rows[0]
        rendered = render_chat(sample["messages"], enable_thinking=True, add_generation_prompt=False)
        assert rendered.startswith("<|im_start|>user\n")
        masked = tokenize_and_mask(tok, sample["messages"], enable_thinking=True)
        assert masked["input_ids"][0] == 0

    # Report renders without error and contains overlap matrix + match diff
    md = render_subsets_report_md(
        subsets=subsets,
        eligibility_stats=res1["eligibility_stats"],
        cleaning_stats=res1["cleaning_stats"],
        match_pairs=pairs,
        val_shortfall=res1["val_shortfall"],
        git_hash="abc",
        seed=0,
        version="v1",
    )
    assert "S1K-match" in md
    assert "S1K-trans" in md
    assert "Örtüşme" in md or "Overlap" in md
    assert "question_cleaned" in md
    assert "S1K-mix" in md and "toplam token" in md.lower()


def test_instruction_cleaning_preserves_content_recomputes_tokens_and_drops_remaining_boxed() -> None:
    from transformers import AutoTokenizer

    from bilgecot.data.subsets import clean_question_instructions

    cfg = load_subsets_config("configs/subsets.yaml")
    tok = AutoTokenizer.from_pretrained("models/bilge-9b-tokenizer-plain")

    # 1. Start, middle, end boilerplate \boxed{} sentences removed cleanly; Turkish İ/I safe
    recs = [
        _make_trace("c1", "q1", user_text=r"NİHAİ CEVABINIZI \boxed{} içinde döndürün. 3 + 5 kaçtır?"),
        _make_trace("c2", "q2", user_text=r"Bir üçgenin alanı kaçtır? Yanıtınızı son olarak \boxed{} içinde döndürün."),
        _make_trace("c3", "q3", user_text=r"İlk bilgi verildi. Son yanıtınızı \boxed{} içinde döndürün. Buna göre x kaçtır?"),
        _make_trace("c4", "q4", user_text=r"Bir kutu sorusu. \boxed{} içinde döndürün."),
        _make_trace("c5", "q5", user_text=r"Sorunun çözümü nedir? Yanıtınızı \[\boxed{}\] içinde döndürün."),
        # MUST NOT delete content-defining sentences!
        _make_trace(
            "keep1",
            "q6",
            user_text=r"Cevap \frac{m}{n} biçimindedir. Lütfen m + n değerini verin. x = 2 olsun.",
        ),
        _make_trace(
            "keep2",
            "q7",
            user_text=r"Sonucu yüzde cinsinden, 2 ondalık basamakla verin. 10'un 3'e oranı nedir?",
        ),
        # Fill-in-the-blank \boxed{\space} stays in question -> excluded by eligibility question_has_boxed!
        _make_trace("drop_box", "q8", user_text=r"Yeni konum orijinin \boxed{\space} birim sağındadır."),
    ]
    cleaned, c_stats = clean_question_instructions(
        recs,
        cfg["instruction_patterns"],
        tokenizer=tok,
        bucket_cfg=cfg["buckets"],
    )
    by_id = {r["id"]: r for r in cleaned}

    assert by_id["c1"]["messages"][0]["content"] == "3 + 5 kaçtır?"
    assert by_id["c1"]["question_cleaned"] is True
    assert by_id["c1"]["total_tokens"] < recs[0]["total_tokens"]  # recomputed!

    assert by_id["c2"]["messages"][0]["content"] == "Bir üçgenin alanı kaçtır?"
    assert by_id["c2"]["question_cleaned"] is True

    assert by_id["c3"]["messages"][0]["content"] == "İlk bilgi verildi. Buna göre x kaçtır?"
    assert by_id["c3"]["question_cleaned"] is True

    assert by_id["c4"]["messages"][0]["content"] == "Bir kutu sorusu."
    assert by_id["c4"]["question_cleaned"] is True

    assert by_id["c5"]["messages"][0]["content"] == "Sorunun çözümü nedir?"
    assert by_id["c5"]["question_cleaned"] is True

    assert "biçimindedir" in by_id["keep1"]["messages"][0]["content"]
    assert "m + n" in by_id["keep1"]["messages"][0]["content"]
    assert by_id["keep1"]["question_cleaned"] is False

    assert "yüzde cinsinden, 2 ondalık" in by_id["keep2"]["messages"][0]["content"]
    assert by_id["keep2"]["question_cleaned"] is False

    assert c_stats["cleaned_count"] == 5
    assert len(c_stats["removed_sentences"]) >= 4

    # Eligibility MUST drop remaining \boxed in question
    elig, estats = filter_eligible_traces(cleaned, cfg["eligibility"], max_total_tokens=cfg["max_total_tokens"])
    elig_ids = {r["id"] for r in elig}
    assert "drop_box" not in elig_ids
    assert estats["dropped"]["question_has_boxed"] == 1
    assert "c1" in elig_ids

    # Cleaning to empty question MUST raise ValueError
    with pytest.raises(ValueError, match="empty|boş"):
        clean_question_instructions(
            [_make_trace("empty", "qe", user_text=r"Nihai cevabınızı \boxed{} içinde döndürün.")],
            cfg["instruction_patterns"],
            tokenizer=tok,
            bucket_cfg=cfg["buckets"],
        )


def test_figure_patterns_new_positives_and_negatives() -> None:
    cfg = load_subsets_config("configs/subsets.yaml")
    positives = [
        _make_trace("p1", "qp1", user_text="Aşağıdaki diyagramda açı kaçtır?"),
        _make_trace("p2", "qp2", user_text="Şekildeki üçgenin alanı nedir?"),
        _make_trace("p3", "qp3", user_text="Verilen şekildeki kenar uzunluğu kaçtır?"),
        _make_trace("p4", "qp4", user_text="Resimde gösterildiği gibi top düşüyor."),
        _make_trace("p5", "qp5", user_text="Bu cismin serbest cisim diyagramını çizin."),
        _make_trace("p6", "qp6", user_text="Soru görseli: soru1.png dosyasını inceleyin."),
        _make_trace("p7", "qp7", user_text="İşte görsel: ![şekil](https://example.com/a.jpg)"),
    ]
    negatives = [
        _make_trace("n1", "qn1", user_text="Bu koşulu sağlayacak şekildeki tüm x değerlerini bulun."),
        _make_trace("n2", "qn2", user_text="Eşitliği sağlayan olacak şekildeki tüm tam sayılar kaç tanedir?"),
        _make_trace("n3", "qn3", user_text="Cismin aldığı şekildeki ivme değeri nedir?"),
        _make_trace("n4", "qn4", user_text="İşlemi şu şekilde düzenleyelim: x + 1 = 5 ise x kaçtır?"),
    ]
    kept, stats = filter_eligible_traces(
        positives + negatives, cfg["eligibility"], max_total_tokens=cfg["max_total_tokens"]
    )
    assert [r["id"] for r in kept] == ["n1", "n2", "n3", "n4"]
    assert stats["dropped"]["figure"] == len(positives)


def test_incomplete_question_filter_drops_truncated_and_keeps_valid() -> None:
    cfg = load_subsets_config("configs/subsets.yaml")
    assert "incomplete_question" in cfg["eligibility"]

    should_drop = [
        _make_trace("d1", "qd1", user_text="Denklemin"),
        _make_trace("d2", "qd2", user_text="Su, yağ ve cıva"),
        _make_trace("d3", "qd3", user_text="Verilen fonksiyon"),
        _make_trace("d4", "qd4", user_text="Eşitsizliği çözün:"),
        _make_trace("d5", "qd5", user_text="Belirli integrali hesaplayın:"),
        _make_trace(
            "d6",
            "qd6",
            user_text="Bir şehirde 57 otobüs güzergahı bulunmaktadır. Şunlar bilinmektedir:",
        ),
    ]
    should_keep = [
        _make_trace("k1", "qk1", user_text="Farkı 133 olan iki kare sayı nedir?"),
        _make_trace("k2", "qk2", user_text=r"$\cos 90^\circ$ hesaplayın."),
        _make_trace("k3", "qk3", user_text="325 g CaCl₂ içinde kaç gram Cl bulunur?"),
        _make_trace(
            "k4",
            "qk4",
            user_text="İki sayının toplamı\nA. 4\nB. 6\nC. 8\nD. 10",
            answer_type="choice",
        ),
        _make_trace("k5", "qk5", user_text="Senedin vade değeri _____ olacaktır."),
        # Turkish uppercase İ/I inside imperative/question words
        _make_trace("k6", "qk6", user_text="Bu sayının değerini BULUNUZ."),
        _make_trace(
            "k7",
            "qk7",
            user_text=r"Değer \textbf{(A)} 2 \textbf{(B)} 5",
            answer_type="choice",
        ),
    ]

    kept, stats = filter_eligible_traces(
        should_drop + should_keep,
        cfg["eligibility"],
        max_total_tokens=cfg["max_total_tokens"],
    )
    assert [r["id"] for r in kept] == [r["id"] for r in should_keep]
    assert stats["dropped"]["incomplete_question"] == len(should_drop)

    md = render_subsets_report_md(
        subsets={"S1K-mid": kept},
        eligibility_stats={"sft_all": stats},
        cleaning_stats={"sft_all": {"input": len(should_drop) + len(should_keep), "cleaned_count": 0}},
        match_pairs=[],
        val_shortfall=[],
        git_hash="abc",
        seed=0,
        version="v1",
    )
    assert "incomplete_question" in md


def test_missing_choices_and_manual_exclude_ids() -> None:
    cfg = load_subsets_config("configs/subsets.yaml")
    expected_manual = {
        "openthoughts_tr_18k:9577",
        "openthoughts_tr_18k:2321",
        "openthoughts_tr_18k:2432",
        "openthoughts_tr_18k:4576",
        "openthoughts_tr_18k:1393",
        "openthoughts_tr_18k:1616",
    }
    assert expected_manual.issubset(set((cfg["eligibility"].get("manual_exclude_ids") or {}).keys()))

    should_drop_missing_choice = [
        _make_trace("mc1", "qmc1", user_text="Bir hayvan izi nerede kolayca görülebilir?", answer_type="choice"),
        _make_trace("mc2", "qmc2", user_text="A noktası ile B noktası arası kaç km'dir?", answer_type="choice"),
    ]
    should_drop_manual = [
        _make_trace("man1", "openthoughts_tr_18k:9577", user_text="Bu sayının değeri nedir?", answer_type="int"),
        _make_trace("man2", "openthoughts_tr_18k:1616", user_text="Bu sayının değeri kaçtır?", answer_type="int"),
    ]
    should_keep = [
        _make_trace("ok1", "qok1", user_text="Sayı kaçtır?\nA 76\nB 77\nC 78", answer_type="choice"),
        _make_trace("ok2", "qok2", user_text="Sayı neydi? A 10 B 12 C 15 D 18 E 25", answer_type="choice"),
        _make_trace("ok3", "qok3", user_text=r"Değer nedir? $\textbf{(A)}\ 3\qquad\textbf{(B)}\ 4$", answer_type="choice"),
        _make_trace("ok4", "qok4", user_text=r"Değer nedir? $\text{(A)} 1 \quad \mathrm{(B)} 2$", answer_type="choice"),
        _make_trace("ok5", "qok5", user_text="Değer nedir?\nA: 10\nB: 20", answer_type="choice"),
        _make_trace("ok6", "qok6", user_text="Değer nedir?\na. 10\nb) 20", answer_type="choice"),
        _make_trace("ok7", "qok7", user_text=r"Değer nedir? \textbf{A.} 10 \textbf{B.} 20", answer_type="choice"),
        _make_trace("ok8", "qok8", user_text="Bir kutuda 5 elma ve 3 armut vardır, toplam kaç meyve vardır?", answer_type="int"),
    ]

    kept, stats = filter_eligible_traces(
        should_drop_missing_choice + should_drop_manual + should_keep,
        cfg["eligibility"],
        max_total_tokens=cfg["max_total_tokens"],
    )
    assert [r["id"] for r in kept] == [r["id"] for r in should_keep]
    assert stats["dropped"]["missing_choices"] == len(should_drop_missing_choice)
    assert stats["dropped"]["manual_exclude"] == len(should_drop_manual)

    md = render_subsets_report_md(
        subsets={"S1K-mid": kept},
        eligibility_stats={"sft_all": stats},
        cleaning_stats={"sft_all": {"input": len(kept) + 4, "cleaned_count": 0}},
        match_pairs=[],
        val_shortfall=[],
        git_hash="abc",
        seed=0,
        version="v1",
    )
    assert "missing_choices" in md
    assert "manual_exclude" in md


def test_match_tolerance_escalation_and_failure() -> None:
    cfg = load_subsets_config("configs/subsets.yaml")["match"]
    trans = [_make_trace("t:1#g0", "t:1", answer_type="int", total_tokens=1500, domain="math")]
    # Candidate is 140 tokens away -> needs escalation from 100 -> 150
    cands_ok = [_make_trace("a:1#g0", "a:1", answer_type="float", total_tokens=1640, domain="math")]
    matched, pairs = match_trans_to_all(trans, cands_ok, cfg, seed=0)
    assert len(matched) == 1
    assert pairs[0]["tolerance_used"] == 150
    assert pairs[0]["token_diff"] == 140

    # Candidate is 350 tokens away (> 300 max) -> MUST raise ValueError
    cands_far = [_make_trace("a:2#g0", "a:2", answer_type="float", total_tokens=1850, domain="math")]
    with pytest.raises(ValueError, match="match|tolerance|300"):
        match_trans_to_all(trans, cands_far, cfg, seed=0)


def test_missing_stratum_raises_explicit_error() -> None:
    cfg = _small_cfg()
    sft_all, sft_trans, sft_val = _make_synthetic_pools(scale=1)
    # Remove ALL science long choice traces -> S2K-mid MUST fail loudly naming the missing stratum
    broken_all = [
        r for r in sft_all if not (r["domain"] == "science" and r["length_bucket"] == "long" and r["answer_type"] == "choice")
    ]
    with pytest.raises(ValueError, match=r"science.*long.*choice|insufficient|eksik"):
        build_all_subsets(broken_all, sft_trans, sft_val, cfg)
