"""Unit tests for Faz 4 filter pipeline (src/bilgecot/data/filter_pipeline.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bilgecot.chat_template import render_chat, tokenize_and_mask
from bilgecot.data.filter_pipeline import (
    assign_length_bucket,
    filter_single_trace,
    load_filters_config,
    run_filter_pipeline,
    validate_disjoint_question_ids,
)


def _good_reasoning(extra_sentences: int = 8) -> str:
    base = [
        "Önce soruda verilen tüm sayısal bilgileri dikkatlice okuyup değişkenleri tanımlayalım.",
        "Bu problemde toplam değer başlangıç miktarı ile eklenen miktarın toplamına eşit olur.",
        "İlk adımda on iki ile yirmi beşi topladığımızda otuz yedi sonucunu elde ederiz.",
        "İkinci adımda bu toplamdan yedi çıkararak ara sonucun otuz olduğunu açıkça görürüz.",
        "Ardından bulunan değeri başlangıç koşuluyla karşılaştırıp hiçbir hata olmadığını kontrol edelim.",
        "Her bir ara işlem matematiksel kurallara ve sorunun Türkçe ifadesine tamamen uygundur.",
        "Son kontrolümüzde elde edilen sayının pozitif ve mantıklı bir değer olduğunu doğruluyoruz.",
        "Bütün bu adımlar birlikte değerlendirildiğinde aradığımız sonuç kesin olarak 30 bulunur.",
    ]
    return "\n\n".join(base[:extra_sentences])


def _make_base_cfg() -> dict:
    cfg = load_filters_config("configs/filters.yaml")
    return cfg


def test_assign_length_bucket_free_and_full_profiles() -> None:
    cfg = _make_base_cfg()
    free_b = cfg["profiles"]["free"]["buckets"]
    assert assign_length_bucket(500, free_b) == "short"
    assert assign_length_bucket(999, free_b) == "short"
    assert assign_length_bucket(1000, free_b) == "medium"
    assert assign_length_bucket(2500, free_b) == "medium"
    assert assign_length_bucket(2501, free_b) == "long"
    assert assign_length_bucket(4096, free_b) == "long"
    assert assign_length_bucket(4097, free_b) == "over_limit"

    full_b = cfg["profiles"]["full"]["buckets"]
    assert assign_length_bucket(1499, full_b) == "short"
    assert assign_length_bucket(1500, full_b) == "medium"
    assert assign_length_bucket(4000, full_b) == "medium"
    assert assign_length_bucket(4001, full_b) == "long"
    assert assign_length_bucket(16384, full_b) == "long"
    assert assign_length_bucket(16385, full_b) == "over_limit"


def test_validate_disjoint_question_ids_raises_on_overlap() -> None:
    validate_disjoint_question_ids(
        {
            "cold": [{"id": "q1"}],
            "val": [{"id": "q2"}],
            "trans": [{"id": "q3"}],
        }
    )
    with pytest.raises(ValueError, match="overlap|disjoint"):
        validate_disjoint_question_ids(
            {
                "cold": [{"id": "q1"}, {"id": "q2"}],
                "val": [{"id": "q2"}],
                "trans": [{"id": "q3"}],
            }
        )


def test_filter_single_trace_order_and_sft_record_contract() -> None:
    from transformers import AutoTokenizer

    cfg = _make_base_cfg()
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer_dir"])
    eval_ngrams: set[tuple[str, ...]] = set()
    # Add one known 13-gram from an eval question
    eval_phrase = (
        "bu soru sadece değerlendirme setinde bulunan ve eğitim verisinde asla geçmemesi gereken özel bir cümledir"
    )
    from bilgecot.data.decontam import extract_word_ngrams

    eval_ngrams.update(extract_word_ngrams(eval_phrase, n=13, short_min_words=6))

    base_q = {
        "id": "barandinho_dapo_math:100",
        "source": "barandinho_dapo_math",
        "license": "apache-2.0",
        "domain": "math",
        "answer_type": "int",
        "difficulty": 0.5,
        "easy": False,
        "gold": "30",
        "question": "Bir kutuda 12 mavi ve 25 kırmızı bilye vardı, 7 tanesi alındı. Kaç bilye kaldı?",
    }

    # 1. Valid trace passes and conforms EXACTLY to SFT schema + render_chat + tokenize_and_mask
    good_tr = {
        "gen_id": "gen0",
        "system_prompt": "YASAKLI SISTEM PROMPTU",
        "reasoning_content": _good_reasoning(),
        "final_answer": r"Toplam 37 bilyeden 7 tanesi alınınca 30 kalır. \boxed{30}",
        "verified": False,  # Must NOT trust verified flag!
    }
    res = filter_single_trace(
        base_q,
        good_tr,
        cfg=cfg,
        profile="free",
        webinstruct_rel_tol=0.01,
        tokenizer=tok,
        eval_ngrams=eval_ngrams,
    )
    assert res["passed"] is True
    assert res["reject_reason"] is None
    rec = res["record"]
    expected_keys = {
        "id",
        "question_id",
        "messages",
        "think_tokens",
        "answer_tokens",
        "total_tokens",
        "length_bucket",
        "tr_ratio",
        "consistency",
        "domain",
        "answer_type",
        "difficulty",
        "easy",
        "source",
        "license",
    }
    assert set(rec.keys()) == expected_keys
    assert rec["id"] == "barandinho_dapo_math:100#gen0"
    assert rec["question_id"] == "barandinho_dapo_math:100"
    assert [m["role"] for m in rec["messages"]] == ["user", "assistant"]
    assert "YASAKLI SISTEM PROMPTU" not in json.dumps(rec["messages"], ensure_ascii=False)
    assert rec["messages"][1]["content"].startswith("<think>\n")
    assert "\n</think>\n\n" in rec["messages"][1]["content"]
    assert rec["consistency"] == "consistent"
    assert rec["tr_ratio"] >= 0.95
    assert rec["total_tokens"] <= 4096

    # Must pass cleanly through Faz 2 render_chat & tokenize_and_mask
    rendered = render_chat(rec["messages"], enable_thinking=True, add_generation_prompt=False)
    assert rendered.startswith("<|im_start|>user\n")
    masked = tokenize_and_mask(tok, rec["messages"], enable_thinking=True)
    assert masked["input_ids"][0] == 0
    assert len(masked["input_ids"]) == rec["total_tokens"]

    # 2. Format error: forbidden tag inside reasoning or empty final_answer
    bad_fmt = dict(good_tr, gen_id="bad_fmt", reasoning_content="Merhaba <think> bozuk etiket")
    r_fmt = filter_single_trace(base_q, bad_fmt, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
    assert r_fmt["passed"] is False and r_fmt["reject_reason"] == "format"

    # 2b. Foreign script filter (right after format): CJK, Hiragana/Katakana, Hangul, Cyrillic, Arabic
    for bad_script in ("Bu nedenle整个过程 tersinir", "yatırıмыının", "これはテスト", "테스트입니다", "الجواب"):
        fs_tr = dict(good_tr, gen_id="fs", reasoning_content=_good_reasoning() + " " + bad_script)
        r_fs = filter_single_trace(base_q, fs_tr, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
        assert r_fs["passed"] is False and r_fs["reject_reason"] == "foreign_script", f"Failed for {bad_script!r}"

    # Greek letters & math symbols MUST NOT trigger foreign_script
    greek_tr = dict(good_tr, gen_id="greek", reasoning_content=_good_reasoning() + " α, θ, Δ, ∑, ₂")
    r_greek = filter_single_trace(base_q, greek_tr, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
    assert r_greek["passed"] is True
    assert r_greek["metrics"]["foreign_script_chars"] == 0

    # 3. Length error (> 4096 in free profile)
    huge_tr = dict(good_tr, gen_id="huge", reasoning_content=" ".join(["farklı" + str(i) for i in range(4200)]))
    r_len = filter_single_trace(base_q, huge_tr, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
    assert r_len["passed"] is False and r_len["reject_reason"] == "length"

    # 4. Short think (< 64 tokens)
    short_tr = dict(good_tr, gen_id="short", reasoning_content="12 + 25 = 37, 37 - 7 = 30.")
    r_short = filter_single_trace(base_q, short_tr, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
    assert r_short["passed"] is False and r_short["reject_reason"] == "short_think"

    # 5. Repetition
    rep_tr = dict(good_tr, gen_id="rep", reasoning_content=" ".join(["bu cümle sürekli tekrarlanır"] * 40))
    r_rep = filter_single_trace(base_q, rep_tr, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
    assert r_rep["passed"] is False and r_rep["reject_reason"] == "repetition"

    # 6. Wrong answer (even when verified=True!)
    wrong_tr = dict(good_tr, gen_id="wrong", verified=True, final_answer=r"Sonuç olarak \boxed{999}.")
    r_wrong = filter_single_trace(base_q, wrong_tr, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
    assert r_wrong["passed"] is False and r_wrong["reject_reason"] == "wrong_answer"

    # 7. Consistency contradiction (final '30' NOT in tail 1500 chars, explicit \boxed{12} in think vs final \boxed{30})
    contra_reasoning = _good_reasoning().replace("30", "on iki").replace("otuz", "on iki") + "\n\nSonuç \\boxed{12}."
    contra_tr = dict(good_tr, gen_id="contra", reasoning_content=contra_reasoning)
    r_contra = filter_single_trace(base_q, contra_tr, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
    assert r_contra["passed"] is False and r_contra["reject_reason"] == "consistency"

    # 8. 13-gram eval overlap inside reasoning/answer
    leak_tr = dict(good_tr, gen_id="leak", reasoning_content=_good_reasoning() + "\n\n" + eval_phrase)
    r_leak = filter_single_trace(base_q, leak_tr, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
    assert r_leak["passed"] is False and r_leak["reject_reason"] == "eval_ngram13"

    # 9. Language mixing (< 0.95 TR)
    en_tr = dict(
        good_tr,
        gen_id="lang",
        reasoning_content=_good_reasoning()
        + "\n\nWait let me double check the entire calculation carefully in English right now.",
    )
    r_lang = filter_single_trace(base_q, en_tr, cfg=cfg, profile="free", webinstruct_rel_tol=0.01, tokenizer=tok, eval_ngrams=eval_ngrams)
    assert r_lang["passed"] is False and r_lang["reject_reason"] == "language"


def test_filter_pipeline_deterministic_and_worker_invariant(tmp_path: Path) -> None:
    cfg = _make_base_cfg()
    questions = [
        {
            "id": f"src:{i}",
            "source": "barandinho_dapo_math",
            "license": "apache-2.0",
            "domain": "math",
            "answer_type": "int",
            "difficulty": 0.5,
            "easy": False,
            "gold": "30",
            "question": f"Soru {i}: 12 + 25 - 7 kaçtır?",
            "traces": [
                {
                    "gen_id": "g1",
                    "reasoning_content": _good_reasoning(),
                    "final_answer": r"Cevap \boxed{30}.",
                    "verified": True,
                },
                {
                    "gen_id": "g0",
                    "reasoning_content": "kısa",
                    "final_answer": r"\boxed{30}",
                    "verified": True,
                },
            ],
        }
        for i in range(6)
    ]

    kept_1, rej_1, stats_1 = run_filter_pipeline(
        questions,
        cfg=cfg,
        profile="free",
        webinstruct_rel_tol=0.01,
        eval_records=[],
        workers=1,
    )
    kept_2, rej_2, stats_2 = run_filter_pipeline(
        questions,
        cfg=cfg,
        profile="free",
        webinstruct_rel_tol=0.01,
        eval_records=[],
        workers=2,
    )
    # Sorted by id & byte-identical across workers=1 vs workers=2
    assert [r["id"] for r in kept_1] == sorted(r["id"] for r in kept_1)
    assert json.dumps(kept_1, ensure_ascii=False, sort_keys=True) == json.dumps(kept_2, ensure_ascii=False, sort_keys=True)
    assert json.dumps(rej_1, ensure_ascii=False, sort_keys=True) == json.dumps(rej_2, ensure_ascii=False, sort_keys=True)
    assert stats_1["filter_counts"] == stats_2["filter_counts"]
    assert len(kept_1) == 6
    assert stats_1["filter_counts"]["short_think"] == 6


def test_foreign_script_config_stratified_limit_and_rejected_jsonl(tmp_path: Path) -> None:
    from bilgecot.data.filter_pipeline import (
        FILTER_ORDER,
        render_filter_report_md,
        write_rejected_jsonl,
        write_rejected_samples_md,
    )

    cfg = _make_base_cfg()
    assert cfg["language"]["max_foreign_script_chars"] == 0
    assert FILTER_ORDER[0] == "format"
    assert FILTER_ORDER[1] == "foreign_script"

    # Build 20 questions across 2 sources (10 each) and test stratified --limit 6 with seed
    questions = []
    for src in ("src_a", "src_b"):
        for i in range(10):
            questions.append(
                {
                    "id": f"{src}:{i:02d}",
                    "source": src,
                    "license": "apache-2.0",
                    "domain": "math",
                    "answer_type": "int",
                    "difficulty": 0.5,
                    "easy": False,
                    "gold": "30",
                    "question": f"Soru {src} {i}: 12 + 25 - 7 kaçtır?",
                    "traces": [
                        {
                            "gen_id": "g0",
                            "reasoning_content": _good_reasoning(),
                            "final_answer": r"Cevap \boxed{30}.",
                            "verified": True,
                        }
                    ],
                }
            )

    kept_s0, _, st_s0 = run_filter_pipeline(
        questions, cfg=cfg, profile="free", eval_records=[], workers=1, limit=6, seed=0
    )
    kept_s0_again, _, _ = run_filter_pipeline(
        questions, cfg=cfg, profile="free", eval_records=[], workers=1, limit=6, seed=0
    )
    kept_s7, _, _ = run_filter_pipeline(
        questions, cfg=cfg, profile="free", eval_records=[], workers=1, limit=6, seed=7
    )
    assert len(kept_s0) == 6
    assert [r["id"] for r in kept_s0] == sorted(r["id"] for r in kept_s0)
    assert [r["id"] for r in kept_s0] == [r["id"] for r in kept_s0_again]
    # Stratified across both sources (3 each) and NOT just the first 6 items
    assert st_s0["per_source"]["src_a"]["traces_in"] == 3
    assert st_s0["per_source"]["src_b"]["traces_in"] == 3
    assert {r["id"] for r in kept_s0} != {r["id"] for r in kept_s7}

    # Rejected JSONL must contain NO text fields; rejected_samples.md shows tail 250 chars for consistency
    fake_rej = [
        {
            "passed": False,
            "reject_reason": "consistency",
            "reject_detail": "think='12',final='15'",
            "gold": "15",
            "reasoning_preview": "BAŞ_METİN_123",
            "reasoning_tail": "SON_250_CHAR_MARKER_XYZ",
            "final_preview": "FINAL_METİN",
            "metrics": {
                "id": f"s:{i}#g0",
                "question_id": f"s:{i}",
                "source": "src_a",
                "domain": "math",
                "answer_type": "int",
                "total_tokens": 200,
                "tr_ratio": 1.0,
            },
        }
        for i in range(15)
    ]
    rej_jsonl = tmp_path / "rejected.jsonl"
    write_rejected_jsonl(rej_jsonl, fake_rej)
    lines = [json.loads(ln) for ln in rej_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 15
    for row in lines:
        assert set(row.keys()) == {"id", "question_id", "source", "domain", "reject_reason", "reject_detail", "metrics"}
        assert "BAŞ_METİN_123" not in json.dumps(row, ensure_ascii=False)
        assert "SON_250_CHAR_MARKER_XYZ" not in json.dumps(row, ensure_ascii=False)
        assert "FINAL_METİN" not in json.dumps(row, ensure_ascii=False)

    rej_md = tmp_path / "rejected_samples.md"
    write_rejected_samples_md(rej_md, fake_rej, per_reason=10, seed=0)
    md_text = rej_md.read_text(encoding="utf-8")
    assert "SON_250_CHAR_MARKER_XYZ" in md_text
    assert "gösterilen: 10 / toplam: 15" in md_text

    # Report renders foreign_script column
    rep_md = render_filter_report_md(
        split_summaries={"cold": st_s0},
        profile="free",
        git_hash="abc",
        seed=0,
        lang_metric_version="v2_formula_filter",
        webinstruct_rel_tol=0.01,
    )
    assert "foreign_script" in rep_md

