"""TDD tests for eval dataset preparation and the 50-question yerli Turkish mini set."""

from __future__ import annotations

from pathlib import Path
import json
import pytest

from bilgecot.answers import answers_equal
from bilgecot.eval.datasets import (
    convert_gsm8k_tr_records,
    convert_math500_tr_records,
    read_jsonl,
    sample_subset,
)
from bilgecot.eval.yerli_tr_mini import build_yerli_tr_mini


def test_convert_gsm8k_tr_records_uses_english_gold_answer() -> None:
    raw = [
        {
            "question translated": "Ali'nin 10 elması var, 4'ünü yedi. Kaç elma kaldı?",
            "gold_answer": "6",
            "__translation_source_line": "1",
        },
        {
            "question translated": "Bir kitap 1.200 sayfa, yarısı kaç sayfa?",
            "gold_answer": "600",
            "__translation_source_line": "2",
        },
    ]
    rows = convert_gsm8k_tr_records(raw)
    assert len(rows) == 2
    assert rows[0]["id"] == "gsm8k_tr:0000"
    assert rows[0]["gold"] == "6"
    assert rows[0]["license"] == "mit"
    assert rows[0]["split"] == "eval"
    assert rows[0]["domain"] == "math"


def test_convert_math500_tr_records_schema() -> None:
    raw = [
        {
            "problem": "x^2 = 9 ise pozitif x kaçtır?",
            "answer": "3",
            "subject": "Algebra",
            "level": "1",
            "unique_id": "test/algebra/1.json",
        }
    ]
    rows = convert_math500_tr_records(raw)
    assert len(rows) == 1
    assert rows[0]["id"] == "math500_tr:0000"
    assert rows[0]["gold"] == "3"
    assert rows[0]["answer_type"] == "expr"
    assert rows[0]["split"] == "eval"


def test_sample_subset_is_deterministic_with_seed() -> None:
    items = [{"id": f"q:{i}", "gold": str(i)} for i in range(500)]
    s1 = sample_subset(items, size=200, seed=0)
    s2 = sample_subset(items, size=200, seed=0)
    s3 = sample_subset(items, size=200, seed=42)
    assert len(s1) == 200
    assert [x["id"] for x in s1] == [x["id"] for x in s2]
    assert [x["id"] for x in s1] != [x["id"] for x in s3]
    assert len({x["id"] for x in s1}) == 200


def test_yerli_tr_mini_has_50_verified_unique_questions() -> None:
    rows = build_yerli_tr_mini()
    assert len(rows) == 50

    ids = [r["id"] for r in rows]
    questions = [r["question"] for r in rows]
    assert len(set(ids)) == 50
    assert len(set(questions)) == 50

    categories = {r["category"] for r in rows}
    assert categories == {"ulestirme", "kesir", "saat_sure", "mevzuat", "para_yazi"}

    for r in rows:
        assert r["split"] == "eval"
        assert r["license"] == "cc-by-4.0"
        assert r["steps"] >= 2
        assert r["gold"]
        # Every gold answer must satisfy self-equality under our answers.py verifier
        assert answers_equal(r["gold"], r["gold"], answer_type=r["answer_type"])
        # Verify the embedded Python check expression matches gold
        assert r["verified_by_python"] is True


def test_read_jsonl_skips_truncated_last_line_with_warning(tmp_path: Path) -> None:
    p = tmp_path / "partial.jsonl"
    p.write_text(
        json.dumps({"id": "q1", "gold": "1"}) + "\n"
        + json.dumps({"id": "q2", "gold": "2"}) + "\n"
        + '{"id": "q3", "gold": "3',  # truncated trailing line
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="truncated"):
        rows = read_jsonl(p, skip_truncated_last_line=True)
    assert [r["id"] for r in rows] == ["q1", "q2"]


def test_read_jsonl_raises_on_corrupted_middle_line(tmp_path: Path) -> None:
    p = tmp_path / "corrupt_mid.jsonl"
    p.write_text(
        json.dumps({"id": "q1"}) + "\n"
        + '{"id": "broken"\n'
        + json.dumps({"id": "q3"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(p, skip_truncated_last_line=True)
