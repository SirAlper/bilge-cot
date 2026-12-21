"""TDD tests for Faz 3: pool assembly, license gate, gold recovery, dedup, splits, download gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bilgecot.data.decontam import (
    YKS_PENDING_WARNING,
    check_decontamination,
    load_aligned_embeddings,
)
from bilgecot.data.pool import (
    DownloadSizeLimitError,
    apply_easy_flags,
    audit_raw_reference_agreement,
    build_kaggle_pool_export,
    check_download_size_gate,
    clean_question_text,
    compute_easy_rate_stats,
    compute_gold_trace_disagreement,
    deduplicate_questions,
    enforce_license_policy,
    group_barandinho_rows,
    has_answer_leak,
    has_broken_markup,
    is_multi_subquestion,
    is_verifiable_record,
    load_easy_flags,
    load_openthoughts_tr_file,
    load_yaml_config,
    parse_barandinho_gen_id,
    render_pool_report,
    resolve_gold_for_record,
    tag_domain_and_difficulty,
)
from bilgecot.data.splits import assign_splits


def test_download_size_gate_stops_above_5gb_and_allows_below() -> None:
    specs_ok = [
        {"repo_id": "a/b", "filename": "x.parquet", "size_bytes": 500_000_000},
        {"repo_id": "c/d", "filename": "y.jsonl.gz", "size_bytes": 400_000_000},
    ]
    total = check_download_size_gate(specs_ok, max_bytes=5 * 1024**3)
    assert total == 900_000_000

    specs_too_big = [
        {"repo_id": "a/b", "filename": "big1.parquet", "size_bytes": 3 * 1024**3},
        {"repo_id": "c/d", "filename": "big2.parquet", "size_bytes": 3 * 1024**3},
    ]
    with pytest.raises(DownloadSizeLimitError, match="5"):
        check_download_size_gate(specs_too_big, max_bytes=5 * 1024**3)


def test_enforce_license_policy_rejects_missing_unknown_and_disallowed() -> None:
    records = [
        {"id": "1", "license": "apache-2.0", "question": "Soru 1"},
        {"id": "2", "license": "MIT", "question": "Soru 2"},
        {"id": "3", "license": "", "question": "Lisans boş"},
        {"id": "4", "license": None, "question": "Lisans None"},
        {"id": "5", "question": "Lisans alanı yok"},
        {"id": "6", "license": "gemma", "question": "Gemma lisansı"},
        {"id": "7", "license": "non-commercial", "question": "MiniMax non-commercial"},
    ]
    kept, rejected = enforce_license_policy(records, allowed_licenses=["apache-2.0", "mit"])
    assert [r["id"] for r in kept] == ["1", "2"]
    assert all(r["license"] in {"apache-2.0", "mit"} for r in kept)
    assert len(rejected) == 5


def test_parse_barandinho_gen_id_and_group_question_traces() -> None:
    assert parse_barandinho_gen_id("dapo_math__dapo_math_42__rank0__gen3", "dapo_math") == (
        "dapo_math:42",
        "42",
        "rank0__gen3",
    )
    assert parse_barandinho_gen_id("webinstruct__419634__rank0__gen1", "webinstruct") == (
        "webinstruct:419634",
        "419634",
        "rank0__gen1",
    )
    assert parse_barandinho_gen_id("dapo_math_original__row7", "dapo_math_original") == (
        "dapo_math_original:row7",
        "7",
        "row7",
    )

    raw_rows = [
        {
            "user_prompt": "3x + 5 = 20 ise x kaçtır?",
            "reasoning_content": "3x = 15, x = 5.",
            "final_answer": "Çözüm: \\boxed{5}",
            "source": "dapo_math",
            "gen_id": "dapo_math__dapo_math_42__rank0__gen0",
            "verified": True,
        },
        {
            "user_prompt": "3x + 5 = 20 ise x kaçtır?",
            "reasoning_content": "20 - 5 = 15, 15 / 3 = 5.",
            "final_answer": "Sonuç: \\boxed{5}",
            "source": "dapo_math",
            "gen_id": "dapo_math__dapo_math_42__rank0__gen1",
            "verified": True,
        },
    ]
    grouped = group_barandinho_rows(
        raw_rows,
        source_name="barandinho_dapo_math",
        license_name="apache-2.0",
        default_domain="math",
    )
    assert len(grouped) == 1
    rec = grouped[0]
    assert rec["id"] == "barandinho_dapo_math:42"
    assert rec["source_item_id"] == "42"
    assert rec["license"] == "apache-2.0"
    assert len(rec["traces"]) == 2
    assert {t["gen_id"] for t in rec["traces"]} == {
        "dapo_math__dapo_math_42__rank0__gen0",
        "dapo_math__dapo_math_42__rank0__gen1",
    }


def test_resolve_gold_matches_reference_with_number_verification_and_consensus_fallback() -> None:
    ref_index = {
        "419634": {
            "question": "A piston has external pressure 9.00 atm, volume changes from 0.130 L to 0.500 L.",
            "answer": "-3.33",
            "answer_type": "Float",
            "category": "Chemistry",
            "difficulty": "University",
        },
        "999": {
            # Mismatched numbers -> must NOT blindly trust ID!
            "question": "Completely different problem with 777 and 888.",
            "answer": "9999",
            "answer_type": "Integer",
        },
    }
    gm_cfg = {
        "min_number_jaccard": 0.5,
        "allow_zero_number_id_match": True,
        "min_consensus_traces": 2,
        "allow_single_verified_boxed": True,
    }

    # Case 1: Reference match verified by shared numbers (9.00, 0.130, 0.500)
    rec_matched = {
        "id": "barandinho_webinstruct:419634",
        "source": "barandinho_webinstruct",
        "source_item_id": "419634",
        "question": "Dış basınç 9,00 atm; hacim 0,130 L'den 0,500 L'ye çıktığında iş nedir?",
        "traces": [{"final_answer": "Cevap: \\boxed{-3.33}", "verified": True}],
    }
    res1 = resolve_gold_for_record(rec_matched, ref_index, ref_name="webinstruct_verified", cfg=gm_cfg)
    assert res1["gold"] == "-3.33"
    assert res1["gold_source"] == "webinstruct_verified"
    assert res1["answer_type"] == "float"

    # Case 2: Reference numbers mismatch -> falls back to verified traces' unanimous \boxed{}
    rec_fallback = {
        "id": "barandinho_webinstruct:999",
        "source": "barandinho_webinstruct",
        "source_item_id": "999",
        "question": "Bir üçgende taban 12 ve yükseklik 7 ise alan kaçtır?",
        "traces": [
            {"final_answer": "Alan = 12*7/2 = \\boxed{42}", "verified": True},
            {"final_answer": "Dolayısıyla \\boxed{42.0} bulunur.", "verified": True},
        ],
    }
    res2 = resolve_gold_for_record(rec_fallback, ref_index, ref_name="webinstruct_verified", cfg=gm_cfg)
    assert res2["gold"] == "42"
    assert res2["gold_source"] == "consensus_boxed"

    # Case 3: Reference mismatch AND traces disagree -> gold remains None (dropped by verifiability filter)
    rec_disagree = {
        "id": "barandinho_webinstruct:999",
        "source": "barandinho_webinstruct",
        "source_item_id": "999",
        "question": "Bir üçgende taban 12 ve yükseklik 7 ise alan kaçtır?",
        "traces": [
            {"final_answer": "\\boxed{42}", "verified": True},
            {"final_answer": "\\boxed{84}", "verified": True},
        ],
    }
    res3 = resolve_gold_for_record(rec_disagree, ref_index, ref_name="webinstruct_verified", cfg=gm_cfg)
    assert res3["gold"] is None
    assert res3["gold_source"] == "unresolved"

    # Case 4: Drifted DAPO index recovered via inverted number-signature index + verified trace agreement
    dapo_ref = {
        "1006": {
            "question": "Find N with 15, 24, 9, and 1000.",
            "answer": "375",
            "answer_type": "expr",
        },
        "9999": {
            "question": "Unrelated problem with 100 and 200.",
            "answer": "50",
            "answer_type": "expr",
        },
    }
    rec_drifted = {
        "id": "barandinho_dapo_math:1000",
        "source": "barandinho_dapo_math",
        "source_item_id": "1000",  # drifted from 1006
        "question": "Eğer 15 bah 24 rah ve 9 rah 15 yah ise 1000 yah kaç bah olur?",
        "traces": [{"final_answer": "Cevap: \\boxed{375}", "verified": True}],
    }
    res4 = resolve_gold_for_record(
        rec_drifted,
        dapo_ref,
        ref_name="dapo_math_17k",
        cfg=gm_cfg,
        enable_num_sig_search=True,
    )
    assert res4["gold"] == "375"
    assert res4["gold_source"] == "dapo_math_17k"

    # Case 5: 1a ID match shares numbers BUT verified traces conflict with ref answer (e.g. ref=28, traces=9)
    # With require_trace_agreement=True -> 1a MUST be rejected and fall through to 1b/2!
    dapo_conflict_ref = {
        "10126": {
            "question": "A problem with 3, 5, 7 whose wrong ref answer is 28.",
            "answer": "28",
            "answer_type": "expr",
        },
    }
    gm_strict = dict(gm_cfg, require_trace_agreement=True, webinstruct_rel_tol=0.01)
    rec_conflict = {
        "id": "barandinho_dapo_math:10126",
        "source": "barandinho_dapo_math",
        "source_item_id": "10126",
        "question": "3, 5 ve 7 sayılarıyla ilgili sorunun cevabı nedir?",
        "traces": [
            {"final_answer": "Cevap: \\boxed{9}", "verified": True},
            {"final_answer": "Sonuç: \\boxed{9}", "verified": True},
        ],
    }
    res5 = resolve_gold_for_record(
        rec_conflict,
        dapo_conflict_ref,
        ref_name="dapo_math_17k",
        cfg=gm_strict,
        enable_num_sig_search=True,
    )
    assert res5["gold"] != "28"
    assert res5["gold"] == "9"
    assert res5["gold_source"] == "consensus_boxed"
    assert res5.get("id_match_rejected_trace_conflict") is True

    # If traces also disagree with each other while ref conflicts -> unresolved (gold=None)
    rec_conflict_disagree = dict(
        rec_conflict,
        traces=[
            {"final_answer": "\\boxed{9}", "verified": True},
            {"final_answer": "\\boxed{11}", "verified": True},
        ],
    )
    res6 = resolve_gold_for_record(
        rec_conflict_disagree,
        dapo_conflict_ref,
        ref_name="dapo_math_17k",
        cfg=gm_strict,
        enable_num_sig_search=True,
    )
    assert res6["gold"] is None
    assert res6["gold_source"] == "unresolved"
    assert res6.get("id_match_rejected_trace_conflict") is True

    # Case 6: WebInstruct ID match conflicts with verified traces -> MUST DROP record (NO fallback to consensus!)
    wi_conflict_ref = {
        "777": {
            "question": "A gas at 350 K and 2.0 atm has volume 5.0 L.",
            "answer": "350 K",
            "answer_type": "Float",
            "category": "Physics",
        }
    }
    gm_wi = dict(gm_strict, webinstruct_drop_on_ref_conflict=True)
    rec_wi_conflict = {
        "id": "barandinho_webinstruct:777",
        "source": "barandinho_webinstruct",
        "source_item_id": "777",
        "question": "350 K ve 2,0 atm basınçta 5,0 L gazın sıcaklığı nedir?",
        "traces": [
            {"final_answer": r"Cevap: \boxed{341.7 \text{ K}}", "verified": True},
            {"final_answer": r"Sonuç: \boxed{341.7 \text{ K}}", "verified": True},
        ],
    }
    res_wi = resolve_gold_for_record(
        rec_wi_conflict,
        wi_conflict_ref,
        ref_name="webinstruct_verified",
        cfg=gm_wi,
    )
    assert res_wi["gold"] is None
    assert res_wi["gold_source"] == "unresolved"
    assert res_wi.get("webinstruct_ref_trace_conflict") is True


def test_audit_raw_reference_agreement_classifies_exact_tolerant_conflict_and_paths() -> None:
    # 1. WebInstruct (direct_id path, no num_sig search)
    wi_ref = {
        "1": {"question": "Pressure 9 atm, volume 1 L", "answer": "42", "answer_type": "Integer"},
        "2": {"question": "Speed 10 m, time 3 s", "answer": "13.33 m", "answer_type": "Float"},
        "3": {"question": "Temp 350 K, mass 2 kg", "answer": "350 K", "answer_type": "Float"},
    }
    raw_records = [
        {
            "id": "barandinho_webinstruct:1",
            "source": "barandinho_webinstruct",
            "source_item_id": "1",
            "question": "Basınç 9 atm, hacim 1 L.",
            "traces": [{"final_answer": r"\boxed{42}", "verified": True}],
        },
        {
            "id": "barandinho_webinstruct:2",
            "source": "barandinho_webinstruct",
            "source_item_id": "2",
            "question": "Hız 10 m, zaman 3 s.",
            "traces": [{"final_answer": r"\boxed{\dfrac{40}{3} \text{ m}}", "verified": True}],
        },
        {
            "id": "barandinho_webinstruct:3",
            "source": "barandinho_webinstruct",
            "source_item_id": "3",
            "question": "Sıcaklık 350 K, kütle 2 kg.",
            "traces": [{"final_answer": r"\boxed{341.7 \text{ K}}", "verified": True}],
        },
        {
            "id": "barandinho_webinstruct:999",
            "source": "barandinho_webinstruct",
            "source_item_id": "999",
            "question": "Referansı olmayan soru 11 ve 22.",
            "traces": [{"final_answer": r"\boxed{33}", "verified": True}],
        },
    ]
    summary, conflicts = audit_raw_reference_agreement(
        raw_records,
        ref_index=wi_ref,
        ref_name="webinstruct_verified",
        source_name="barandinho_webinstruct",
        cfg={"min_number_jaccard": 0.5, "webinstruct_rel_tol": 0.01},
    )
    assert summary["direct_id_matched"] == 3
    assert summary["num_sig_matched"] == 0
    assert summary["ref_not_found"] == 1
    assert summary["matched_ref"] == 3
    assert summary["exact_match"] == 1
    assert summary["tolerant_match"] == 1
    assert summary["conflict"] == 1
    assert len(conflicts) == 1
    assert conflicts[0]["id"] == "barandinho_webinstruct:3"
    assert conflicts[0]["raw_ref_answer"] == "350 K"

    # 2. DAPO (drifted num_sig path): matching candidate -> num_sig_matched;
    #    no candidate agreeing with traces -> ref_not_found (NOT conflict!)
    from bilgecot.data.pool import build_reference_number_index

    dapo_ref = {
        "105": {"question": "Numbers 15, 24, 9, 1000", "answer": "375", "answer_type": "expr"},
        "200": {"question": "Numbers 1, 2, 7 different problem", "answer": "999", "answer_type": "expr"},
    }
    dapo_inv = build_reference_number_index(dapo_ref)
    dapo_rows = [
        # Drifted ID 100 -> recovers 105 via num_sig + trace agreement
        {
            "id": "barandinho_dapo_math:100",
            "source": "barandinho_dapo_math",
            "source_item_id": "100",
            "question": "15, 24, 9 ve 1000 sayıları",
            "traces": [{"final_answer": r"\boxed{375}", "verified": True}],
        },
        # Drifted ID 300 shares {1, 2, 7} with 200, but 200 has answer 999 != 42 -> ref_not_found (NOT conflict!)
        {
            "id": "barandinho_dapo_math:300",
            "source": "barandinho_dapo_math",
            "source_item_id": "300",
            "question": "1, 2 ve 7 sayılarıyla başka bir soru",
            "traces": [{"final_answer": r"\boxed{42}", "verified": True}],
        },
    ]
    d_sum, d_confs = audit_raw_reference_agreement(
        dapo_rows,
        ref_index=dapo_ref,
        ref_name="dapo_math_17k",
        source_name="barandinho_dapo_math",
        cfg={"min_number_jaccard": 0.5, "webinstruct_rel_tol": 0.01},
        ref_num_index=dapo_inv,
    )
    assert d_sum["direct_id_matched"] == 0
    assert d_sum["num_sig_matched"] == 1
    assert d_sum["exact_match"] == 1
    assert d_sum["conflict"] == 0
    assert d_sum["ref_not_found"] == 1
    assert d_confs == []


def test_compute_gold_trace_disagreement_by_source_and_gold_source() -> None:
    records = [
        {
            "id": "d:1",
            "source": "barandinho_dapo_math",
            "gold": "9",
            "gold_source": "dapo_math_17k",
            "answer_type": "int",
            "traces": [{"final_answer": "\\boxed{9}", "verified": True}],
        },
        {
            "id": "d:2",
            "source": "barandinho_dapo_math",
            "gold": "28",
            "gold_source": "dapo_math_17k",
            "answer_type": "int",
            "traces": [{"final_answer": "\\boxed{9}", "verified": True}],
        },
        {
            "id": "w:1",
            "source": "barandinho_webinstruct",
            "gold": "13.33 m",
            "gold_source": "webinstruct_verified",
            "answer_type": "float",
            "traces": [{"final_answer": r"\boxed{\dfrac{40}{3} \text{ m}}", "verified": True}],
        },
        {
            "id": "w:2",
            "source": "barandinho_webinstruct",
            "gold": "350 K",
            "gold_source": "webinstruct_verified",
            "answer_type": "float",
            "traces": [{"final_answer": r"\boxed{341.7 \text{ K}}", "verified": True}],
        },
    ]
    audit = compute_gold_trace_disagreement(records, webinstruct_rel_tol=0.01)
    by_key = {(r["source"], r["gold_source"]): r for r in audit}
    d_row = by_key[("barandinho_dapo_math", "dapo_math_17k")]
    assert d_row["total"] == 2
    assert d_row["conflicts"] == 1
    assert d_row["conflict_rate"] == pytest.approx(0.5)

    w_row = by_key[("barandinho_webinstruct", "webinstruct_verified")]
    assert w_row["total"] == 2
    assert w_row["conflicts"] == 1
    assert w_row["conflict_rate"] == pytest.approx(0.5)


def test_clean_question_text_and_answer_leak_detection() -> None:
    # {eq}...{/eq} and WebInstruct #...# -> $...$
    q_eq = "Basınç {eq}9.00 \\ atm{/eq} ve hacim {eq}0.130 \\ L{/eq} olsun."
    assert clean_question_text(q_eq) == "Basınç $9.00 \\ atm$ ve hacim $0.130 \\ L$ olsun."

    q_hash = "Kütlesi # 5 kg# olan cisim #20 cm# sıkıştırır; formül #PtCl_4*2KCl#."
    assert clean_question_text(q_hash) == "Kütlesi $5 kg$ olan cisim $20 cm$ sıkıştırır; formül $PtCl_4*2KCl$."

    # Same cleanup applies to gold
    assert clean_question_text("{eq}3x + 1{/eq}") == "$3x + 1$"
    assert clean_question_text("#K_2[PtCl_6]#") == "$K_2[PtCl_6]$"

    # Unclosed {eq} or {/eq} remaining after clean_question_text -> broken_markup
    assert has_broken_markup(clean_question_text("Basınç {eq}9.00 \\ atm{/eq} olsun.")) is False
    assert has_broken_markup(clean_question_text("Eksik kapanış {eq}9.00 \\ atm olsun.")) is True
    assert has_broken_markup(clean_question_text("Eksik açılış 9.00 \\ atm{/eq} olsun.")) is True
    assert has_broken_markup(clean_question_text("Büyük harf {EQ}x+1 kaldı.")) is True

    # Answer leak detection: leaks MUST be flagged
    assert has_answer_leak(
        "Su damlasının kaç fazla elektron yüküne sahip olması gerekir? (Cevap: 1.56 x 10^9 C)",
        gold="1.5625e9 C",
    ) is True
    assert has_answer_leak(
        "Bir üçgenin alanı kaçtır? Cevap: 42",
        gold="42",
    ) is True
    assert has_answer_leak(
        "x değerini bulun. Cevabınız: 3/4",
        gold="3/4",
    ) is True

    # Formatting / rounding instructions are NOT answer leaks
    assert has_answer_leak(
        "Toplam tutar kaç TL'dir? (Cevabınızı en yakın dolara yuvarlayınız)",
        gold="1250",
    ) is False
    assert has_answer_leak(
        "Getiri kaçtır? (Ara hesaplamaları yuvarlamayın ve cevabınızı 2 ondalık basamağa yuvarlayın, örn., 32.16.)",
        gold="2102.80",
    ) is False
    assert has_answer_leak(
        "Değeri hesaplayın. (Cevap: en yakın tam sayıya yuvarlayınız)",
        gold="18",
    ) is False


def test_verifiability_and_multi_subquestion_filters() -> None:
    verif_cfg = {
        "disallowed_raw_answer_types": ["string", "other", "list"],
        "max_prose_words": 2,
        "reject_english_sentence_gold": True,
    }
    assert is_verifiable_record({"gold": "42", "answer_type": "int", "raw_answer_type": "Integer"}, verif_cfg) is True
    assert is_verifiable_record({"gold": "\\frac{3}{4}", "answer_type": "expr", "raw_answer_type": "Expression"}, verif_cfg) is True
    assert is_verifiable_record({"gold": "C", "answer_type": "choice", "raw_answer_type": "Multiple Choice"}, verif_cfg) is True
    assert is_verifiable_record({"gold": "0.80%", "answer_type": "float", "raw_answer_type": "Percentage"}, verif_cfg) is True
    assert is_verifiable_record({"gold": "\\text{doğu}", "answer_type": "expr"}, verif_cfg) is True

    # Disallowed WebInstruct raw_answer_type: String / Other / List -> rejected
    assert is_verifiable_record({"gold": "42", "answer_type": "expr", "raw_answer_type": "String"}, verif_cfg) is False
    assert is_verifiable_record({"gold": "x+1", "answer_type": "expr", "raw_answer_type": "Other"}, verif_cfg) is False
    assert is_verifiable_record({"gold": "1, 2, 3", "answer_type": "expr", "raw_answer_type": "List"}, verif_cfg) is False

    # Prose / English sentence gold (>=3 alphabetic words outside \text{} or English sentence) -> rejected
    assert is_verifiable_record(
        {"gold": "The rate increases because of higher temperature", "answer_type": "expr"}, verif_cfg
    ) is False
    assert is_verifiable_record(
        {"gold": "No real solution exists", "answer_type": "expr"}, verif_cfg
    ) is False
    assert is_verifiable_record(
        {"gold": "cannot be determined", "answer_type": "expr"}, verif_cfg
    ) is False
    assert is_verifiable_record(
        {"gold": "bir iki üç dört", "answer_type": "expr"}, verif_cfg
    ) is False

    # Unparseable LaTeX expr -> math_verify fails -> rejected (no vacuous gold==gold!)
    assert is_verifiable_record({"gold": "\\unknownmacro{{{", "answer_type": "expr"}, verif_cfg) is False

    assert is_verifiable_record({"gold": "", "answer_type": "int"}, verif_cfg) is False
    assert is_verifiable_record({"gold": None, "answer_type": "expr"}, verif_cfg) is False
    assert is_verifiable_record({"gold": "def f(): pass", "answer_type": "code", "tests": ["assert f()"]}, verif_cfg) is True
    assert is_verifiable_record({"gold": "def f(): pass", "answer_type": "code"}, verif_cfg) is False

    assert is_multi_subquestion("a) x değerini bulun.\nb) y değerini bulun.", domain="math") is True
    assert is_multi_subquestion("x kaçtır? Peki y kaçtır?", domain="math") is True
    assert is_multi_subquestion("3x + 5 = 20 olduğuna göre x kaçtır?", domain="math") is False


def test_domain_mapping_includes_business_other_stem_and_flags_unmapped_categories() -> None:
    r_biz = tag_domain_and_difficulty({"source": "barandinho_webinstruct", "source_category": "Business", "question": "Kar?"})
    assert r_biz["domain"] == "math"
    assert r_biz.get("unmapped_category") is None

    r_stem = tag_domain_and_difficulty({"source": "barandinho_webinstruct", "source_category": "Other STEM", "question": "Deney?"})
    assert r_stem["domain"] == "science"
    assert r_stem.get("unmapped_category") is None

    # Unknown category must NOT silently fall back to default_domain ("science")
    r_hist = tag_domain_and_difficulty(
        {"source": "barandinho_webinstruct", "default_domain": "science", "source_category": "History", "question": "1923?"}
    )
    assert r_hist["domain"] == "unmapped"
    assert r_hist["unmapped_category"] == "History"


def test_openthoughts_traces_are_unverified_and_gold_source_is_self_answer_unverified(tmp_path: Path) -> None:
    p = tmp_path / "ot.jsonl"
    p.write_text(
        '{"prompt": "2+2 kaçtır?", "response": "<|begin_of_thought|>2+2=4.<|end_of_thought|><|begin_of_solution|>Cevap: \\\\boxed{4}<|end_of_solution|>"}\n',
        encoding="utf-8",
    )
    recs, n_raw = load_openthoughts_tr_file(p, source_name="openthoughts_tr_18k", license_name="mit")
    assert n_raw == 1
    assert recs[0]["traces"][0]["verified"] is False

    # Default config (allow_unverified_self_answer=False): must NOT produce single_verified_boxed
    gm_strict = {
        "min_number_jaccard": 0.5,
        "allow_zero_number_id_match": True,
        "min_consensus_traces": 2,
        "allow_single_verified_boxed": True,
        "allow_unverified_self_answer": False,
    }
    res_strict = resolve_gold_for_record(recs[0], None, ref_name=None, cfg=gm_strict)
    assert res_strict["gold"] is None
    assert res_strict["gold_source"] == "unresolved"

    # With allow_unverified_self_answer=True (for translation ablation): gold_source="self_answer_unverified"
    gm_trans = dict(gm_strict, allow_unverified_self_answer=True)
    res_trans = resolve_gold_for_record(recs[0], None, ref_name=None, cfg=gm_trans)
    assert res_trans["gold"] == "4"
    assert res_trans["gold_source"] == "self_answer_unverified"


def test_question_level_deduplication_exact_and_minhash_merges_traces() -> None:
    records = [
        {
            "id": "src:1",
            "question": "Bir sınıfta 18 kız ve 12 erkek öğrenci vardır. Toplam öğrenci sayısı kaçtır?",
            "gold": "30",
            "answer_type": "int",
            "traces": [{"gen_id": "g1", "final_answer": "\\boxed{30}"}],
        },
        # Exact normalized duplicate (punctuation/case/space) with matching gold -> merges traces
        {
            "id": "src:2",
            "question": "bir sınıfta 18 kız ve 12 erkek öğrenci vardır, toplam öğrenci sayısı kaçtır!",
            "gold": "30.0",
            "answer_type": "int",
            "traces": [{"gen_id": "g2", "final_answer": "\\boxed{30}"}],
        },
        # Near-duplicate (MinHash Jaccard >= 0.8) with matching gold -> merges traces
        {
            "id": "src:3",
            "question": "Bir sınıfta 18 kız ve 12 erkek öğrenci vardır. Toplam öğrenci sayısı kaçtır acaba?",
            "gold": "30",
            "answer_type": "int",
            "traces": [{"gen_id": "g3", "final_answer": "\\boxed{30}"}],
        },
        # Distinct question
        {
            "id": "src:4",
            "question": "Karekök 144 ile küpkök 27 toplamının iki katı kaçtır?",
            "gold": "30",
            "answer_type": "int",
            "traces": [{"gen_id": "g4", "final_answer": "\\boxed{30}"}],
        },
    ]
    deduped, stats = deduplicate_questions(
        records,
        {"minhash_threshold": 0.8, "minhash_num_perm": 128, "minhash_shingle_size": 5},
    )
    assert len(deduped) == 2
    assert deduped[0]["id"] == "src:1"
    # Traces from matching-gold duplicates merged onto surviving question record
    assert len(deduped[0]["traces"]) == 3
    assert stats["dropped_exact"] == 1
    assert stats["dropped_exact_gold_mismatch"] == 0
    assert stats["dropped_minhash"] == 1
    assert stats["dropped_minhash_gold_mismatch"] == 0


def test_deduplicate_questions_does_not_merge_traces_on_gold_mismatch() -> None:
    records = [
        {
            "id": "src:base",
            "question": "Bir sınıfta 18 kız ve 12 erkek öğrenci vardır. Toplam öğrenci sayısı kaçtır?",
            "gold": "30",
            "answer_type": "int",
            "traces": [{"gen_id": "g_base", "final_answer": "\\boxed{30}"}],
        },
        # Exact text duplicate with DIFFERENT gold -> dropped, trace MUST NOT merge
        {
            "id": "src:exact_diff_gold",
            "question": "Bir sınıfta 18 kız ve 12 erkek öğrenci vardır. Toplam öğrenci sayısı kaçtır?",
            "gold": "40",
            "answer_type": "int",
            "traces": [{"gen_id": "g_bad_exact", "final_answer": "\\boxed{40}"}],
        },
        # Near-duplicate (MinHash) with DIFFERENT gold -> dropped, trace MUST NOT merge
        {
            "id": "src:near_diff_gold",
            "question": "Bir sınıfta 18 kız ve 12 erkek öğrenci vardır. Toplam öğrenci sayısı kaçtır hemen?",
            "gold": "35",
            "answer_type": "int",
            "traces": [{"gen_id": "g_bad_near", "final_answer": "\\boxed{35}"}],
        },
    ]
    deduped, stats = deduplicate_questions(
        records,
        {"minhash_threshold": 0.8, "minhash_num_perm": 128, "minhash_shingle_size": 5},
    )
    assert len(deduped) == 1
    assert deduped[0]["id"] == "src:base"
    assert [t["gen_id"] for t in deduped[0]["traces"]] == ["g_base"]
    assert stats["dropped_exact"] == 1
    assert stats["dropped_exact_gold_mismatch"] == 1
    assert stats["dropped_minhash"] == 1
    assert stats["dropped_minhash_gold_mismatch"] == 1


def test_deduplicate_questions_picks_highest_jaccard_and_is_byte_identical_across_pythonhashseed() -> None:
    # Build overlapping near-duplicates where multiple kept items exceed threshold,
    # so candidate ordering determines which kept record receives the trace!
    records = [
        {
            "id": "c0",
            "question": "Bir depoda 100 elma ve 50 armut bulunmaktadır toplam meyve sayısı kaçtır acaba",
            "gold": "150",
            "answer_type": "int",
            "traces": [{"gen_id": "t0"}],
        },
        {
            "id": "c1",
            "question": "Bir depoda 100 elma ve 50 armut bulunmaktadır toplam meyve sayısı kaçtır şimdi hızlı",
            "gold": "150",
            "answer_type": "int",
            "traces": [{"gen_id": "t1"}],
        },
        # Slightly modified variant of c0 vs another distinct cluster
        {
            "id": "c2",
            "question": "Bir okulda 240 öğrenci ve 12 öğretmen vardır her sınıfta kaç öğrenci olur acaba",
            "gold": "20",
            "answer_type": "int",
            "traces": [{"gen_id": "t2"}],
        },
        {
            "id": "c3",
            "question": "Bir okulda 240 öğrenci ve 12 öğretmen vardır her sınıfta kaç öğrenci olur lütfen",
            "gold": "20",
            "answer_type": "int",
            "traces": [{"gen_id": "t3"}],
        },
        {
            "id": "c4",
            "question": "Bir okulda 240 öğrenci ve 12 öğretmen vardır her sınıfta kaç öğrenci olur hemen",
            "gold": "20",
            "answer_type": "int",
            "traces": [{"gen_id": "t4"}],
        },
    ]
    # Add 20 more near-duplicate variants to stress LSH bucket iteration across hash seeds
    for k in range(20):
        records.append(
            {
                "id": f"dup_{k}",
                "question": f"Bir okulda 240 öğrenci ve 12 öğretmen vardır her sınıfta kaç öğrenci olur {k}",
                "gold": "20" if k % 2 == 0 else "25",
                "answer_type": "int",
                "traces": [{"gen_id": f"td_{k}"}],
            }
        )

    script = (
        "import json, sys; "
        "from bilgecot.data.pool import deduplicate_questions; "
        "recs = json.loads(sys.stdin.read()); "
        "kept, stats = deduplicate_questions(recs, {'minhash_threshold': 0.7, 'minhash_num_perm': 128, 'minhash_shingle_size': 5}); "
        "sys.stdout.write(json.dumps({'kept': kept, 'stats': stats}, ensure_ascii=False, sort_keys=True))"
    )
    payload = json.dumps(records, ensure_ascii=False)

    outputs = []
    for hash_seed in ("0", "1"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH="src")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=payload,
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        outputs.append(proc.stdout.encode("utf-8"))

    assert outputs[0] == outputs[1]

    # Explicitly verify highest-Jaccard wins over smaller index when both exceed threshold
    kept_j, _ = deduplicate_questions(
        [
            {
                "id": "k0",
                "question": "bir iki uc dort bes alti yedi sekiz dokuz on elma armut kiraz",
                "gold": "1",
                "answer_type": "int",
                "traces": [{"gen_id": "tk0"}],
            },
            {
                "id": "k1",
                "question": "bir iki uc dort bes alti yedi sekiz dokuz on kavun karpuz uzum",
                "gold": "1",
                "answer_type": "int",
                "traces": [{"gen_id": "tk1"}],
            },
            {
                "id": "qm",
                "question": "bir iki uc dort bes alti yedi sekiz dokuz on kavun karpuz uzum mu",
                "gold": "1",
                "answer_type": "int",
                "traces": [{"gen_id": "tqm"}],
            },
        ],
        {"minhash_threshold": 0.65, "minhash_num_perm": 128, "minhash_shingle_size": 5},
    )
    assert [r["id"] for r in kept_j] == ["k0", "k1"]
    assert [t["gen_id"] for t in kept_j[1]["traces"]] == ["tk1", "tqm"]


def test_assign_splits_is_deterministic_random_stratified_and_preserves_dapo_in_cold() -> None:
    records = []
    for i in range(400):
        is_dapo = i < 120
        rec = tag_domain_and_difficulty(
            {
                "id": f"src:{i:04d}",
                "source": "barandinho_dapo_math" if is_dapo else "barandinho_webinstruct",
                "license": "apache-2.0",
                "question": f"Soru {i}: x^2 + {i}x + 1 = 0 denklemini çöz.",
                "gold": str(i),
                "answer_type": "int",
                "default_domain": "math" if is_dapo else "science",
                # Even if DAPO has highest difficulty / longest traces, RL must NOT steal DAPO from cold!
                "difficulty": 0.95 if is_dapo else 0.40,
                "traces": [{"gen_id": f"g{i}", "reasoning_content": "x" * (9000 if is_dapo else 500)}],
            }
        )
        records.append(rec)

    splits_cfg = {
        "seed": 0,
        "val_size": 20,
        "rl_size": 30,
        "stratify_by": ["domain", "source"],
    }
    split_a = assign_splits(records, splits_cfg)
    split_b = assign_splits(records, splits_cfg)
    split_seed1 = assign_splits(records, dict(splits_cfg, seed=1))

    # Same seed -> identical
    assert [r["id"] for r in split_a["val"]] == [r["id"] for r in split_b["val"]]
    assert [r["id"] for r in split_a["rl"]] == [r["id"] for r in split_b["rl"]]
    assert [r["id"] for r in split_a["cold"]] == [r["id"] for r in split_b["cold"]]

    # Different seed -> actually different random draws (shuffle is NOT canceled by id sorting!)
    assert {r["id"] for r in split_a["rl"]} != {r["id"] for r in split_seed1["rl"]}

    val_ids = {r["id"] for r in split_a["val"]}
    rl_ids = {r["id"] for r in split_a["rl"]}
    cold_ids = {r["id"] for r in split_a["cold"]}

    assert len(val_ids) == 20
    assert len(rl_ids) == 30
    assert len(cold_ids) == 350
    assert val_ids.isdisjoint(rl_ids)
    assert val_ids.isdisjoint(cold_ids)
    assert rl_ids.isdisjoint(cold_ids)

    # DAPO math questions must remain >= 85% in cold!
    dapo_in_cold = sum(1 for r in split_a["cold"] if r["source"] == "barandinho_dapo_math")
    assert dapo_in_cold / 120 >= 0.85


def test_kaggle_export_pre_decontam_covers_main_and_trans_for_embedding_rerun(tmp_path: Path) -> None:
    # Include a record that will be caught by n-gram/num_sig on pass 1 so we verify
    # re-running build_pool with Kaggle embeddings NEVER fails with missing ID ValueError.
    main_deduped = [
        {"id": "main:1", "source": "barandinho_dapo_math", "license": "apache-2.0", "domain": "math", "question": "Soru 1: 10 + 20?", "gold": "30", "answer_type": "int"},
        {"id": "main:2", "source": "barandinho_webinstruct", "license": "apache-2.0", "domain": "science", "question": "Soru 2: 5 mol gaz", "gold": "5", "answer_type": "int"},
    ]
    trans_deduped = [
        {"id": "trans:1", "source": "openthoughts_tr_18k", "license": "mit", "domain": "math", "question": "Çeviri 1: 3x=9", "gold": "3", "answer_type": "int"},
        {"id": "trans:2", "source": "openthoughts_tr_18k", "license": "mit", "domain": "math", "question": "Çeviri 2: 4x=16", "gold": "4", "answer_type": "int"},
    ]

    exported = build_kaggle_pool_export(main_deduped, trans_deduped)
    assert len(exported) == 4
    assert all(r.get("id") for r in exported)
    assert [r["pool_role"] for r in exported] == [
        "main",
        "main",
        "translation_ablation",
        "translation_ablation",
    ]
    assert all("split" not in r for r in exported)

    # Simulate Kaggle saving embeddings for exported records + public eval, then re-running decontam
    emb_path = tmp_path / "pool_embeddings.npy"
    ids_path = tmp_path / "pool_embedding_ids.json"
    eval_emb_path = tmp_path / "eval_embeddings.npy"
    eval_ids_path = tmp_path / "eval_embedding_ids.json"

    pool_vecs = np.array(
        [
            [1.0, 0.0],  # main:1 -> matches eval (cos=1.0)
            [0.0, 1.0],  # main:2 -> clean
            [0.98, 0.2],  # trans:1 -> matches eval (cos=0.98 >= 0.92)
            [0.0, 1.0],  # trans:2 -> clean
        ],
        dtype=np.float32,
    )
    np.save(emb_path, pool_vecs)
    ids_path.write_text(json.dumps([r["id"] for r in exported]), encoding="utf-8")

    eval_records = [{"id": "eval:0", "source_file": "gsm8k_tr.jsonl", "question": "Farklı metin ama yakın vektör", "gold": "30"}]
    np.save(eval_emb_path, np.array([[1.0, 0.0]], dtype=np.float32))
    eval_ids_path.write_text(json.dumps(["eval:0"]), encoding="utf-8")

    # Both main_deduped AND trans_deduped align cleanly without ValueError
    main_emb = load_aligned_embeddings(main_deduped, emb_path, ids_path)
    trans_emb = load_aligned_embeddings(trans_deduped, emb_path, ids_path)
    eval_emb = load_aligned_embeddings(eval_records, eval_emb_path, eval_ids_path)

    dcfg = {"ngram_size": 13, "semantic_cosine_threshold": 0.92}
    main_clean, main_flag, m_stats = check_decontamination(
        main_deduped, eval_records, dcfg, candidate_embeddings=main_emb, eval_embeddings=eval_emb
    )
    trans_clean, trans_flag, t_stats = check_decontamination(
        trans_deduped, eval_records, dcfg, candidate_embeddings=trans_emb, eval_embeddings=eval_emb
    )
    assert [r["id"] for r in main_clean] == ["main:2"]
    assert [r["id"] for r in main_flag] == ["main:1"]
    assert m_stats["flagged_semantic"] == 1
    assert [r["id"] for r in trans_clean] == ["trans:2"]
    assert [r["id"] for r in trans_flag] == ["trans:1"]
    assert t_stats["flagged_semantic"] == 1


def test_render_pool_report_includes_cross_tab_dirty_hash_deferred_sources_and_counters() -> None:
    pool_cfg = load_yaml_config("configs/pool.yaml")
    deferred = pool_cfg["deferred_sources"]
    assert len(deferred) == 3
    deferred_ids = {d["repo_id"] for d in deferred}
    assert deferred_ids == {
        "AlicanKiraz0/Turkish-CoT-Instruct-Dataset",
        "Ethosoft/OpenR1TurkishReasoning",
        "barandinho/turkish-math-rlvr",
    }

    md = render_pool_report(
        source_stats={
            "barandinho_dapo_math": {
                "raw_rows": 100,
                "questions": 40,
                "broken_markup": 1,
                "after_license": 39,
                "id_match_rejected_trace_conflict": 3,
                "webinstruct_ref_trace_conflict": 2,
                "after_gold": 38,
                "unverifiable_gold": 2,
                "after_verifiable": 36,
                "answer_leak": 1,
                "after_subq": 34,
                "after_dedup": 33,
                "after_decontam": 32,
            }
        },
        gold_source_counts={"dapo_math_17k": 28, "consensus_boxed": 4},
        domain_counts={"math": 32},
        source_domain_counts={"barandinho_dapo_math": {"math": 32}},
        unmapped_category_counts={"History": 3},
        split_counts={"cold": 24, "rl": 4, "val": 4},
        eval_file_hashes={"gsm8k_tr.jsonl": "abc123", "math500_tr.jsonl": "def456"},
        yks_present=False,
        decontam_stats={"flagged_total": 1, "flagged_ngram": 1, "flagged_number_signature": 0, "flagged_semantic": 0},
        dedup_stats={
            "dropped_exact": 5,
            "dropped_exact_gold_mismatch": 1,
            "dropped_minhash": 3,
            "dropped_minhash_gold_mismatch": 2,
        },
        gold_trace_audit=[
            {
                "source": "barandinho_dapo_math",
                "gold_source": "dapo_math_17k",
                "total": 28,
                "conflicts": 0,
                "conflict_rate": 0.0,
            }
        ],
        raw_ref_audit=[
            {
                "source": "barandinho_dapo_math",
                "ref_name": "dapo_math_17k",
                "direct_id_matched": 5,
                "num_sig_matched": 23,
                "ref_not_found": 4,
                "matched_ref": 28,
                "exact_match": 28,
                "tolerant_match": 0,
                "conflict": 0,
                "conflict_rate": 0.0,
            }
        ],
        git_hash="8ecdf2d-dirty",
        seed=0,
        deferred_sources=deferred,
        translation_stats={
            "openthoughts_tr_18k": {
                "raw_rows": 50,
                "broken_markup": 2,
                "after_gold": 48,
                "unverifiable_gold": 5,
                "after_verifiable": 43,
                "answer_leak": 1,
                "after_dedup": 41,
                "after_decontam": 39,
            }
        },
        translation_gold_source_counts={"self_answer_unverified": 39},
        translation_decontam_stats={"flagged_total": 2, "flagged_ngram": 1, "flagged_number_signature": 1, "flagged_semantic": 0},
    )
    assert "abc123" in md
    assert "def456" in md
    assert "8ecdf2d-dirty" in md
    assert YKS_PENDING_WARNING in md
    assert "barandinho_dapo_math" in md
    assert "dapo_math_17k" in md
    assert "self_answer_unverified" in md
    assert "unmapped_category" in md
    assert "broken_markup" in md
    assert "dropped_minhash_gold_mismatch" in md
    assert "id_match_rejected_trace_conflict" in md
    assert "webinstruct_ref_trace_conflict" in md
    assert "direct_id" in md
    assert "num_sig" in md
    assert "Referans Bulunamadı" in md
    assert "Gold–İz Uyumsuzluk" in md
    assert "History" in md
    assert "turkish-math-rlvr" in md
    assert "MiniMax-M3" in md
    assert "A5 ablation" in md
    assert "Kaynak × Alan" in md
    assert "pass_rate" in md

    # Verify deferred_sources is NOT hardcoded in pool.py (passing [] omits them)
    md_no_def = render_pool_report(
        source_stats={"s": {"raw_rows": 1}},
        gold_source_counts={},
        domain_counts={},
        split_counts={},
        eval_file_hashes={},
        yks_present=True,
        decontam_stats={"flagged_total": 0},
        git_hash="abc",
        seed=0,
        deferred_sources=[],
    )
    assert "AlicanKiraz0" not in md_no_def
    assert "turkish-math-rlvr" not in md_no_def


def test_clean_question_text_fixes_formfeed_and_strips_control_chars() -> None:
    from bilgecot.data.pool import clean_question_text_with_stats

    # \x0c + letters -> \f + letters
    out1, st1 = clean_question_text_with_stats("Cevap \x0crac{m}{n}")
    assert out1 == r"Cevap \frac{m}{n}"
    assert st1["fixed_formfeed"] == 1
    assert st1["removed_control_chars"] == 0

    # Remaining control chars removed (e.g. \x14)
    out2, st2 = clean_question_text_with_stats("$x \\le\x14 2y$")
    assert out2 == r"$x \le 2y$"
    assert st2["fixed_formfeed"] == 0
    assert st2["removed_control_chars"] == 1

    # \n and \t untouched; standalone \x0c and C0/C1 control chars stripped
    out3, st3 = clean_question_text_with_stats("\tSatır 1\nSatır 2\x00\x0b\x0c!\x7f\x85")
    assert out3 == "\tSatır 1\nSatır 2!"
    assert st3["fixed_formfeed"] == 0
    assert st3["removed_control_chars"] == 5

    # Convenience wrapper keeps returning str
    assert clean_question_text("Cevap \x0crac{m}{n}") == r"Cevap \frac{m}{n}"
    assert clean_question_text("$x \\le\x14 2y$") == r"$x \le 2y$"

    # Report renders control-char fix/removal columns per source and manual_review count
    md = render_pool_report(
        source_stats={
            "barandinho_dapo_math": {
                "raw_rows": 10,
                "questions": 5,
                "fixed_formfeed": 3,
                "removed_control_chars": 2,
            }
        },
        gold_source_counts={},
        domain_counts={"math": 5},
        split_counts={"cold": 5},
        eval_file_hashes={},
        yks_present=True,
        decontam_stats={
            "flagged_total": 4,
            "flagged_ngram": 1,
            "flagged_number_signature": 1,
            "flagged_semantic": 1,
            "flagged_manual_review": 1,
        },
        git_hash="abc",
        seed=0,
    )
    assert "fixed_formfeed" in md
    assert "removed_control_chars" in md
    assert "manual_review" in md


def test_clean_traces_control_chars_and_report_counters() -> None:
    from bilgecot.data.pool import clean_traces_control_chars

    traces = [
        {
            "gen_id": "g0",
            "reasoning_content": "Adım 1:\t\x0crac{1}{2}\nAdım 2:\x14 temiz",
            "final_answer": r"Sonuç: \boxed{\x0crac{1}{2}}".replace(r"\x0c", "\x0c"),
            "verified": True,
        },
        {
            "gen_id": "g1",
            "reasoning_content": "Normal metin\nSatır 2\tOK",
            "final_answer": r"\boxed{1}",
            "verified": True,
        },
    ]
    cleaned, stats = clean_traces_control_chars(traces)
    assert cleaned[0]["reasoning_content"] == "Adım 1:\t\\frac{1}{2}\nAdım 2: temiz"
    assert cleaned[0]["final_answer"] == r"Sonuç: \boxed{\frac{1}{2}}"
    assert cleaned[0]["gen_id"] == "g0"
    assert cleaned[1]["reasoning_content"] == "Normal metin\nSatır 2\tOK"
    assert stats["trace_fixed_formfeed"] == 2
    assert stats["trace_removed_control_chars"] == 1

    # Original traces must not be mutated
    assert "\x0c" in traces[0]["reasoning_content"]

    md = render_pool_report(
        source_stats={
            "barandinho_dapo_math": {
                "raw_rows": 2,
                "questions": 1,
                "fixed_formfeed": 1,
                "removed_control_chars": 0,
                "trace_fixed_formfeed": 2,
                "trace_removed_control_chars": 1,
            }
        },
        gold_source_counts={},
        domain_counts={"math": 1},
        split_counts={"cold": 1},
        eval_file_hashes={},
        yks_present=True,
        decontam_stats={"flagged_total": 0},
        git_hash="abc",
        seed=0,
    )
    assert "trace_fixed_formfeed" in md
    assert "trace_removed_control_chars" in md


def test_apply_easy_flags_tags_main_nulls_translation_and_reports_rates(tmp_path: Path) -> None:
    pool_cfg = load_yaml_config("configs/pool.yaml")
    assert pool_cfg["filters"]["easy_keep_fraction"] == 1.0
    assert pool_cfg["filters"]["easy_rel_tol"] == pytest.approx(0.0001)
    assert pool_cfg["filters"]["easy_max_missing"] == 200
    assert pool_cfg["gold_matching"]["webinstruct_rel_tol"] == pytest.approx(0.01)
    assert pool_cfg["decontam"]["semantic_cosine_threshold"] == pytest.approx(0.85)
    assert pool_cfg["decontam"]["manual_exclude_ids"] == {
        "barandinho_dapo_math:13978": "math500_tr:0138",
        "barandinho_dapo_math:4051": "math500_tr:0217",
        "barandinho_dapo_math:1108": "math500_tr:0217",
        "barandinho_dapo_math:12280": "math500_tr:0237",
    }

    flags_path = tmp_path / "easy_flags.jsonl"
    flags_rows = [
        {"id": "d:1", "source": "barandinho_dapo_math", "domain": "math", "pred": "15", "easy": True},
        {"id": "d:2", "source": "barandinho_dapo_math", "domain": "math", "pred": "10", "easy": False},
        # Kaggle flagged all four below as easy=True with old loose tolerance; local recompute must flip to False
        {"id": "w:1", "source": "barandinho_webinstruct", "domain": "science", "pred": "142,000", "easy": True},
        {"id": "w:2", "source": "barandinho_webinstruct", "domain": "science", "pred": "250", "easy": True},
        {"id": "w:3", "source": "barandinho_webinstruct", "domain": "science", "pred": "92,50", "easy": True},
        {"id": "w:4", "source": "barandinho_webinstruct", "domain": "science", "pred": "1", "easy": True},
        # Choice record: must become easy=None with easy_reason="choice_single_guess"
        {"id": "w:c1", "source": "barandinho_webinstruct", "domain": "science", "pred": "C", "easy": True},
        # Exact chemical equation stays easy=True; mismatched chemical equation flips to False
        {"id": "w:ch_ok", "source": "barandinho_webinstruct", "domain": "science", "pred": "2NaNO3 → 2NaNO2 + O2", "easy": True},
        {"id": "w:ch_bad", "source": "barandinho_webinstruct", "domain": "science", "pred": r"$C_6H_6 + 3HNO_3 \rightarrow", "easy": True},
    ]
    flags_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in flags_rows) + "\n",
        encoding="utf-8",
    )

    loaded = load_easy_flags(flags_path)
    main_recs = [
        {"id": "d:1", "source": "barandinho_dapo_math", "domain": "math", "question": "q1", "gold": "15", "answer_type": "int"},
        {"id": "d:2", "source": "barandinho_dapo_math", "domain": "math", "question": "q2", "gold": "42", "answer_type": "int"},
        {"id": "w:1", "source": "barandinho_webinstruct", "domain": "science", "question": "q3", "gold": "$141,897", "answer_type": "float"},
        {"id": "w:2", "source": "barandinho_webinstruct", "domain": "science", "question": "q4", "gold": r"248.4 \, \text{mL}", "answer_type": "float"},
        {"id": "w:3", "source": "barandinho_webinstruct", "domain": "science", "question": "q5", "gold": "93.0365", "answer_type": "float"},
        {"id": "w:4", "source": "barandinho_webinstruct", "domain": "science", "question": "q6", "gold": "1.0005", "answer_type": "float"},
        {"id": "w:c1", "source": "barandinho_webinstruct", "domain": "science", "question": "q7", "gold": "C", "answer_type": "choice"},
        {"id": "w:ch_ok", "source": "barandinho_webinstruct", "domain": "science", "question": "q8", "gold": "2NaNO3 → 2NaNO2 + O2", "answer_type": "expr"},
        {"id": "w:ch_bad", "source": "barandinho_webinstruct", "domain": "science", "question": "q9", "gold": "C6H6 + 3HNO3 → C6H3N3O6 + 3H2O", "answer_type": "expr"},
    ]
    trans_recs = [
        {"id": "t:1", "source": "openthoughts_tr_18k", "domain": "math", "question": "qt1", "gold": "5", "answer_type": "int"},
    ]

    tagged_main, tagged_trans = apply_easy_flags(
        main_recs,
        loaded,
        trans_records=trans_recs,
        easy_rel_tol=pool_cfg["filters"]["easy_rel_tol"],
    )
    # No easy=true record is deleted!
    assert len(tagged_main) == 9
    by_id = {r["id"]: r for r in tagged_main}

    assert by_id["d:1"]["easy"] is True
    assert by_id["d:1"]["easy_raw"] is True
    assert by_id["d:1"]["easy_pred"] == "15"
    assert by_id["d:2"]["easy"] is False
    assert by_id["d:2"]["easy_raw"] is False

    for bad_id in ("w:1", "w:2", "w:3", "w:4", "w:ch_bad"):
        assert by_id[bad_id]["easy_raw"] is True
        assert by_id[bad_id]["easy"] is False, f"{bad_id} should recompute to easy=False"

    assert by_id["w:ch_ok"]["easy_raw"] is True
    assert by_id["w:ch_ok"]["easy"] is True

    assert by_id["w:c1"]["easy_raw"] is True
    assert by_id["w:c1"]["easy"] is None
    assert by_id["w:c1"]["easy_reason"] == "choice_single_guess"

    # Translation ablation records keep null easy/easy_pred/easy_raw/easy_reason
    assert len(tagged_trans) == 1
    assert tagged_trans[0]["easy"] is None
    assert tagged_trans[0]["easy_raw"] is None
    assert tagged_trans[0]["easy_pred"] is None
    assert tagged_trans[0]["easy_reason"] is None

    # Original input lists untouched
    assert "easy" not in main_recs[0]
    assert "easy" not in trans_recs[0]

    stats = compute_easy_rate_stats(tagged_main)
    stat_map = {(s["domain"], s["source"]): s for s in stats}
    assert stat_map[("math", "barandinho_dapo_math")]["total"] == 2
    assert stat_map[("math", "barandinho_dapo_math")]["choice_none"] == 0
    assert stat_map[("math", "barandinho_dapo_math")]["easy_raw"] == 1
    assert stat_map[("math", "barandinho_dapo_math")]["easy"] == 1
    assert stat_map[("math", "barandinho_dapo_math")]["easy_rate"] == pytest.approx(0.5)

    wi = stat_map[("science", "barandinho_webinstruct")]
    assert wi["total"] == 7
    assert wi["choice_none"] == 1
    assert wi["evaluated"] == 6
    assert wi["easy_raw"] == 7
    assert wi["easy"] == 1
    assert wi["easy_rate"] == pytest.approx(1 / 6)

    md = render_pool_report(
        source_stats={"barandinho_dapo_math": {"raw_rows": 2}},
        gold_source_counts={},
        domain_counts={"math": 2, "science": 7},
        split_counts={"cold": 9},
        eval_file_hashes={},
        yks_present=True,
        decontam_stats={"flagged_total": 0},
        git_hash="abc",
        seed=0,
        easy_rate_stats=stats,
        easy_keep_fraction=1.0,
        easy_rel_tol=0.0001,
    )
    assert "easy_keep_fraction" in md
    assert "easy_raw" in md
    assert "choice" in md.lower()
    assert "50.00%" in md
    assert "16.67%" in md
    assert "barandinho_dapo_math" in md
    assert "barandinho_webinstruct" in md


def test_apply_easy_flags_raises_on_missing_id_and_bad_schema(tmp_path: Path) -> None:
    flags_path = tmp_path / "easy_flags.jsonl"
    flags_path.write_text(
        json.dumps({"id": "d:1", "pred": "42", "easy": True}) + "\n",
        encoding="utf-8",
    )
    loaded = load_easy_flags(flags_path)
    main_recs = [
        {"id": "d:1", "source": "s", "domain": "math", "gold": "42", "answer_type": "int"},
        {"id": "d:missing", "source": "s", "domain": "math", "gold": "10", "answer_type": "int"},
    ]
    # Within easy_max_missing -> marked easy=None, easy_reason="no_flag" (no error)
    tagged, _ = apply_easy_flags(main_recs, loaded, easy_max_missing=200)
    by_id = {r["id"]: r for r in tagged}
    assert by_id["d:1"]["easy"] is True
    assert by_id["d:missing"]["easy"] is None
    assert by_id["d:missing"]["easy_raw"] is None
    assert by_id["d:missing"]["easy_pred"] is None
    assert by_id["d:missing"]["easy_reason"] == "no_flag"

    stats = compute_easy_rate_stats(tagged)
    assert len(stats) == 1
    assert stats[0]["total"] == 2
    assert stats[0]["no_flag"] == 1
    assert stats[0]["evaluated"] == 1
    assert stats[0]["easy"] == 1
    assert stats[0]["easy_rate"] == pytest.approx(1.0)

    md = render_pool_report(
        source_stats={"s": {"raw_rows": 2}},
        gold_source_counts={},
        domain_counts={"math": 2},
        split_counts={"cold": 2},
        eval_file_hashes={},
        yks_present=True,
        decontam_stats={"flagged_total": 0},
        git_hash="abc",
        seed=0,
        easy_rate_stats=stats,
        easy_keep_fraction=1.0,
        easy_rel_tol=0.0001,
    )
    assert "no_flag" in md

    # Exceeding easy_max_missing -> MUST raise ValueError
    main_recs_two_missing = main_recs + [
        {"id": "d:missing2", "source": "s", "domain": "math", "gold": "11", "answer_type": "int"},
    ]
    with pytest.raises(ValueError, match="missing"):
        apply_easy_flags(main_recs_two_missing, loaded, easy_max_missing=1)

    # Non-bool easy field must raise ValueError
    bad_path = tmp_path / "bad_easy.jsonl"
    bad_path.write_text(
        json.dumps({"id": "d:1", "pred": "42", "easy": "yes"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bool"):
        load_easy_flags(bad_path)

    # Duplicate id must raise ValueError
    dup_path = tmp_path / "dup_easy.jsonl"
    dup_path.write_text(
        json.dumps({"id": "d:1", "pred": "42", "easy": True}) + "\n"
        + json.dumps({"id": "d:1", "pred": "42", "easy": False}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_easy_flags(dup_path)


def test_build_pool_cli_without_and_with_easy_flags(tmp_path: Path) -> None:
    import yaml

    raw_dir = tmp_path / "raw"
    src_dir = raw_dir / "test__src"
    src_dir.mkdir(parents=True)
    main_file = src_dir / "main.jsonl"
    main_rows = [
        {
            "user_prompt": "Bir kutuda 10 kalem ve 5 silgi vardır. Toplam kaç nesne vardır?",
            "reasoning_content": "10 + 5 = 15",
            "final_answer": r"Sonuç: \boxed{15}",
            "source": "dapo_math",
            "gen_id": "dapo_math__dapo_math_1__rank0__gen0",
            "verified": True,
        },
        {
            "user_prompt": "Bir trende 30 yolcu vardı, 12 yolcu indi. Kaç yolcu kaldı?",
            "reasoning_content": "30 - 12 = 18",
            "final_answer": r"Sonuç: \boxed{18}",
            "source": "dapo_math",
            "gen_id": "dapo_math__dapo_math_2__rank0__gen0",
            "verified": True,
        },
        {
            "user_prompt": "Kenar uzunluğu 7 cm olan bir karenin alanı kaç santimetrekaredir?",
            "reasoning_content": "7 * 7 = 49",
            "final_answer": r"Sonuç: \boxed{49}",
            "source": "dapo_math",
            "gen_id": "dapo_math__dapo_math_3__rank0__gen0",
            "verified": True,
        },
    ]
    main_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in main_rows) + "\n", encoding="utf-8")

    trans_dir = raw_dir / "test__trans"
    trans_dir.mkdir(parents=True)
    trans_file = trans_dir / "trans.jsonl"
    trans_file.write_text(
        json.dumps(
            {
                "prompt": "Bir bahçede 8 ağaç ve 4 çiçek vardır. Toplam kaç bitki vardır?",
                "response": r"<|begin_of_thought|>8+4=12<|end_of_thought|><|begin_of_solution|>\boxed{12}<|end_of_solution|>",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "dummy_eval.jsonl").write_text(
        json.dumps({"id": "e:1", "question": "Tamamen farklı bir eval sorusu nedir?", "gold": "99"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    def _make_pool_cfg(out_subdir: str, *, easy_max_missing: int = 200) -> Path:
        base = tmp_path / out_subdir
        cfg = {
            "seed": 0,
            "max_download_bytes": 5368709120,
            "raw_dir": str(raw_dir),
            "processed_dir": str(base / "processed"),
            "eval_dir": str(eval_dir),
            "yks_subdir": "yks",
            "report_path": str(base / "pool_report.md"),
            "outputs_dir": str(base / "outputs"),
            "allowed_licenses": ["apache-2.0", "mit"],
            "gold_references": {},
            "sources": [
                {
                    "name": "barandinho_dapo_math",
                    "repo_id": "test/src",
                    "license": "apache-2.0",
                    "pool_role": "main",
                    "format": "barandinho_jsonl_gz",
                    "gold_ref": None,
                    "default_domain": "math",
                    "files": ["main.jsonl"],
                },
                {
                    "name": "openthoughts_tr_18k",
                    "repo_id": "test/trans",
                    "license": "mit",
                    "pool_role": "translation_ablation",
                    "format": "openthoughts_jsonl",
                    "gold_ref": None,
                    "default_domain": "math",
                    "allow_unverified_self_answer": True,
                    "files": ["trans.jsonl"],
                },
            ],
            "gold_matching": {
                "min_number_jaccard": 0.5,
                "allow_zero_number_id_match": True,
                "require_trace_agreement": True,
                "webinstruct_drop_on_ref_conflict": True,
                "webinstruct_rel_tol": 0.01,
                "min_consensus_traces": 2,
                "allow_single_verified_boxed": True,
                "allow_unverified_self_answer": False,
            },
            "verifiability": {
                "disallowed_raw_answer_types": ["string", "other", "list"],
                "max_prose_words": 2,
                "reject_english_sentence_gold": True,
            },
            "deferred_sources": [],
            "filters": {
                "clean_question_markup": True,
                "reject_broken_markup": True,
                "reject_answer_leak": True,
                "reject_multi_subquestion": True,
                "easy_rel_tol": 0.0001,
                "easy_max_missing": easy_max_missing,
                "easy_keep_fraction": 1.0,
                "minhash_threshold": 0.8,
                "minhash_num_perm": 128,
                "minhash_shingle_size": 5,
            },
            "decontam": {
                "ngram_size": 13,
                "short_question_min_words": 6,
                "number_overlap_min_numbers": 3,
                "number_overlap_min_jaccard": 0.8,
                "number_overlap_min_token_jaccard": 0.25,
                "semantic_cosine_threshold": 0.92,
                "calibration_sample_size": 30,
            },
            "sample_review_size": 3,
        }
        p = tmp_path / f"{out_subdir}_pool.yaml"
        p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        return p

    splits_cfg_path = tmp_path / "splits.yaml"
    splits_cfg_path.write_text(
        yaml.safe_dump({"seed": 0, "val_size": 1, "rl_size": 1, "stratify_by": ["domain", "source"]}),
        encoding="utf-8",
    )

    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH="src")

    # Run 1: WITHOUT --easy-flags -> no easy/easy_pred keys, no easy table in report
    cfg_no_flags = _make_pool_cfg("run_no_flags")
    subprocess.run(
        [
            sys.executable,
            "scripts/build_pool.py",
            "--pool-config", str(cfg_no_flags),
            "--splits-config", str(splits_cfg_path),
            "--no-download",
            "--run-id", "test_run",
        ],
        env=env,
        check=True,
    )
    proc_no = tmp_path / "run_no_flags" / "processed"
    all_no_recs: list[dict] = []
    for fname in ("pool_cold.jsonl", "pool_rl.jsonl", "pool_val.jsonl", "pool_trans.jsonl"):
        for ln in (proc_no / fname).read_text(encoding="utf-8").splitlines():
            rec = json.loads(ln)
            assert "easy" not in rec
            assert "easy_raw" not in rec
            assert "easy_pred" not in rec
            assert "easy_reason" not in rec
            all_no_recs.append(rec)
    report_no = (tmp_path / "run_no_flags" / "pool_report.md").read_text(encoding="utf-8")
    assert "easy_keep_fraction" not in report_no

    # Run 2: WITH --easy-flags -> same record IDs/fields PLUS easy & easy_pred (trans=null)
    flags_path = tmp_path / "easy_flags.jsonl"
    flags_path.write_text(
        "\n".join(
            json.dumps(r, ensure_ascii=False)
            for r in [
                {"id": "barandinho_dapo_math:1", "pred": "15", "easy": True},
                # Kaggle falsely said easy=True, but gold is 18 and pred is 20 -> recomputed easy MUST be False
                {"id": "barandinho_dapo_math:2", "pred": "20", "easy": True},
                {"id": "barandinho_dapo_math:3", "pred": "49", "easy": True},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_with_flags = _make_pool_cfg("run_with_flags")
    subprocess.run(
        [
            sys.executable,
            "scripts/build_pool.py",
            "--pool-config", str(cfg_with_flags),
            "--splits-config", str(splits_cfg_path),
            "--no-download",
            "--run-id", "test_run",
            "--easy-flags", str(flags_path),
        ],
        env=env,
        check=True,
    )
    proc_yes = tmp_path / "run_with_flags" / "processed"
    for fname in ("pool_cold.jsonl", "pool_rl.jsonl", "pool_val.jsonl"):
        no_lines = [json.loads(ln) for ln in (proc_no / fname).read_text(encoding="utf-8").splitlines()]
        yes_lines = [json.loads(ln) for ln in (proc_yes / fname).read_text(encoding="utf-8").splitlines()]
        assert len(no_lines) == len(yes_lines)
        for r_no, r_yes in zip(no_lines, yes_lines, strict=True):
            assert isinstance(r_yes["easy"], bool)
            assert isinstance(r_yes["easy_raw"], bool)
            assert "easy_pred" in r_yes
            assert "easy_reason" in r_yes
            if r_yes["id"] == "barandinho_dapo_math:2":
                assert r_yes["easy_raw"] is True
                assert r_yes["easy"] is False
            stripped = {k: v for k, v in r_yes.items() if k not in {"easy", "easy_raw", "easy_pred", "easy_reason"}}
            assert stripped == r_no
    trans_yes = [json.loads(ln) for ln in (proc_yes / "pool_trans.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(trans_yes) == 1
    assert trans_yes[0]["easy"] is None
    assert trans_yes[0]["easy_raw"] is None
    assert trans_yes[0]["easy_pred"] is None
    assert trans_yes[0]["easy_reason"] is None

    report_yes = (tmp_path / "run_with_flags" / "pool_report.md").read_text(encoding="utf-8")
    assert "easy_keep_fraction" in report_yes
    assert "easy_raw" in report_yes
    assert "66.67%" in report_yes  # 2/3 recomputed easy

    # Run 3: WITH --easy-flags missing MORE than easy_max_missing -> must exit non-zero
    bad_flags = tmp_path / "incomplete_flags.jsonl"
    bad_flags.write_text(
        json.dumps({"id": "barandinho_dapo_math:1", "pred": "15", "easy": True}) + "\n",
        encoding="utf-8",
    )
    cfg_bad = _make_pool_cfg("run_bad_flags", easy_max_missing=1)
    proc_bad = subprocess.run(
        [
            sys.executable,
            "scripts/build_pool.py",
            "--pool-config", str(cfg_bad),
            "--splits-config", str(splits_cfg_path),
            "--no-download",
            "--run-id", "test_run",
            "--easy-flags", str(bad_flags),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode != 0
    assert "missing" in (proc_bad.stderr + proc_bad.stdout).lower()
