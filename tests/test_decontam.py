"""TDD tests for Faz 3: decontamination (13-gram, Turkish number-signature, YKS audit, embeddings)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bilgecot.data.decontam import (
    YKS_PENDING_WARNING,
    check_decontamination,
    collect_eval_corpus,
    extract_number_signature,
    load_aligned_embeddings,
    sha256_file,
    validate_embedding_args,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_extract_number_signature_normalizes_turkish_and_english_numbers() -> None:
    tr_text = "Bir şirketin geliri 12.000 TL'dir. Oranı 0,25 olup 3/4 kısmı harcandı."
    en_like = "Gelir 12000 TL, oran 0.25 ve 0.75 bölümü kullanıldı."
    sig_tr = extract_number_signature(tr_text)
    sig_en = extract_number_signature(en_like)
    assert sig_tr == sig_en
    assert 12000.0 in sig_tr
    assert 0.25 in sig_tr
    assert 0.75 in sig_tr


def test_collect_eval_corpus_hashes_all_files_and_flags_missing_yks(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    f1 = eval_dir / "gsm8k_tr.jsonl"
    _write_jsonl(
        f1,
        [{"id": "gsm:0", "question": "Ali'nin 12 elması var, 5 tanesini yedi.", "gold": "7"}],
    )

    records, file_hashes, yks_present = collect_eval_corpus(eval_dir, yks_subdir="yks")
    assert len(records) == 1
    assert yks_present is False
    assert "gsm8k_tr.jsonl" in file_hashes
    assert file_hashes["gsm8k_tr.jsonl"] == sha256_file(f1)

    # Now add a local YKS file — must be picked up and hashed
    yks_file = eval_dir / "yks" / "tyt_2025.jsonl"
    _write_jsonl(
        yks_file,
        [{"id": "yks:1", "question": "Bir okulda 240 öğrenci vardır.", "gold": "60"}],
    )
    records2, file_hashes2, yks_present2 = collect_eval_corpus(eval_dir, yks_subdir="yks")
    assert len(records2) == 2
    assert yks_present2 is True
    assert "yks/tyt_2025.jsonl" in file_hashes2
    assert file_hashes2["yks/tyt_2025.jsonl"] == sha256_file(yks_file)


def test_decontam_catches_13gram_overlap_and_passes_clean_questions() -> None:
    eval_records = [
        {
            "id": "gsm8k_tr:10",
            "source_file": "gsm8k_tr.jsonl",
            "question": (
                "Janet'in ördekleri günde 16 yumurta yumurtluyor. Her sabah kahvaltıda "
                "üç yumurta yiyor ve arkadaşlarına kek yapmak için dört yumurta kullanıyor. "
                "Kalan yumurtaları pazarda tanesi 2 TL'den satıyor."
            ),
            "gold": "18",
        }
    ]
    candidates = [
        # Contaminated by verbatim 13-gram substring
        {
            "id": "cand:bad_ngram",
            "question": (
                "Problem: Janet'in ördekleri günde 16 yumurta yumurtluyor. Her sabah kahvaltıda "
                "üç yumurta yiyor ve arkadaşlarına kek yapmak için dört yumurta kullanıyor. "
                "Günlük geliri kaç liradır?"
            ),
            "gold": "18",
        },
        # Completely unrelated clean math problem
        {
            "id": "cand:clean",
            "question": (
                "Bir dikdörtgenin çevresi 54 cm ve uzun kenarı kısa kenarının iki katıdır. "
                "Alanı kaç santimetrekaredir?"
            ),
            "gold": "162",
        },
    ]
    cfg = {
        "ngram_size": 13,
        "short_question_min_words": 6,
        "number_overlap_min_numbers": 3,
        "number_overlap_min_jaccard": 0.8,
        "number_overlap_min_token_jaccard": 0.25,
        "semantic_cosine_threshold": 0.92,
    }
    clean, flagged, stats = check_decontamination(candidates, eval_records, cfg)
    assert [r["id"] for r in clean] == ["cand:clean"]
    assert [r["id"] for r in flagged] == ["cand:bad_ngram"]
    assert flagged[0]["decontam_reason"] == "ngram_13"
    assert stats["flagged_ngram"] == 1
    assert stats["flagged_total"] == 1


def test_decontam_catches_paraphrased_number_signature_without_false_positives() -> None:
    eval_records = [
        {
            "id": "gsm8k_tr:42",
            "source_file": "gsm8k_tr.jsonl",
            "question": (
                "Bir kütüphanede 12.000 kitap bulunuyor. Bunların 0,25 kadarı tarih kitabı, "
                "1.850 tanesi roman ve kalanı bilim kitabıdır. Bilim kitapları kaç tanedir?"
            ),
            "gold": "7150",
        }
    ]
    candidates = [
        # Paraphrased (no 13-gram overlap!) with identical Turkish-normalized numbers + shared topic words
        {
            "id": "cand:paraphrase_leak",
            "question": (
                "Kütüphanedeki toplam 12000 kitaptan 0.25 oranında tarih, 1850 adet roman vardır. "
                "Geriye kalan bilim kitaplarının sayısını bulunuz."
            ),
            "gold": "7150",
        },
        # Unrelated problem that happens to share the same numbers? Different words & different gold -> clean
        {
            "id": "cand:coincidental_numbers",
            "question": (
                "Bir kimya deneyinde 12000 mL çözeltiye 0.25 mol sodyum ve 1850 gram buz eklendi. "
                "Son sıcaklığı hesaplayınız."
            ),
            "gold": "12",
        },
    ]
    cfg = {
        "ngram_size": 13,
        "short_question_min_words": 6,
        "number_overlap_min_numbers": 3,
        "number_overlap_min_jaccard": 0.8,
        "number_overlap_min_token_jaccard": 0.25,
        "semantic_cosine_threshold": 0.92,
    }
    clean, flagged, stats = check_decontamination(candidates, eval_records, cfg)
    assert [r["id"] for r in flagged] == ["cand:paraphrase_leak"]
    assert flagged[0]["decontam_reason"] == "number_signature"
    assert [r["id"] for r in clean] == ["cand:coincidental_numbers"]
    assert stats["flagged_number_signature"] == 1


def test_decontam_catches_semantic_cosine_with_precomputed_embeddings() -> None:
    eval_records = [
        {
            "id": "yks:2025:1",
            "source_file": "yks/tyt_2025.jsonl",
            "question": "Bir araç A şehrinden B şehrine sabit hızla gidiyor.",
            "gold": "80",
        }
    ]
    candidates = [
        {"id": "cand:sem_dup", "question": "Bir otomobil sabit süratle iki kent arasını kateder.", "gold": "80"},
        {"id": "cand:sem_far", "question": "Asal sayıların sonsuzluğunu gösterin.", "gold": "0"},
    ]
    # Unit-normalized synthetic embeddings (no model loaded on Mac)
    eval_emb = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    cand_emb = np.array(
        [
            [0.96, 0.28, 0.0],  # cosine = 0.96 >= 0.92 -> flagged
            [0.10, 0.995, 0.0],  # cosine = 0.10 < 0.92 -> clean
        ],
        dtype=np.float32,
    )
    cfg = {
        "ngram_size": 13,
        "short_question_min_words": 6,
        "number_overlap_min_numbers": 3,
        "number_overlap_min_jaccard": 0.8,
        "number_overlap_min_token_jaccard": 0.25,
        "semantic_cosine_threshold": 0.92,
    }
    clean, flagged, stats = check_decontamination(
        candidates,
        eval_records,
        cfg,
        candidate_embeddings=cand_emb,
        eval_embeddings=eval_emb,
    )
    assert [r["id"] for r in flagged] == ["cand:sem_dup"]
    assert flagged[0]["decontam_reason"] == "semantic_cosine"
    assert flagged[0]["decontam_score"] == pytest.approx(0.96, abs=1e-4)
    assert [r["id"] for r in clean] == ["cand:sem_far"]
    assert stats["flagged_semantic"] == 1
    assert YKS_PENDING_WARNING == "YKS kontrolü bekliyor, Faz 9 öncesi yeniden çalıştır"


def test_load_aligned_embeddings_aligns_by_id_and_raises_on_missing_or_mismatch(tmp_path: Path) -> None:
    emb_path = tmp_path / "emb.npy"
    ids_path = tmp_path / "ids.json"

    arr = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    np.save(emb_path, arr)
    ids_path.write_text(json.dumps(["id_b", "id_a", "id_c"]), encoding="utf-8")

    # Reordered records must align to exact matching rows by ID
    records = [{"id": "id_a"}, {"id": "id_b"}]
    aligned = load_aligned_embeddings(records, emb_path, ids_path)
    assert aligned.shape == (2, 2)
    assert np.allclose(aligned[0], [0.0, 1.0])
    assert np.allclose(aligned[1], [1.0, 0.0])

    # Missing ID must raise ValueError (NEVER return zero vector)
    with pytest.raises(ValueError, match="missing"):
        load_aligned_embeddings([{"id": "id_a"}, {"id": "id_nonexistent"}], emb_path, ids_path)

    # Shape / ID-count mismatch must raise ValueError
    bad_ids_path = tmp_path / "bad_ids.json"
    bad_ids_path.write_text(json.dumps(["id_a", "id_b"]), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch|rows|length"):
        load_aligned_embeddings([{"id": "id_a"}], emb_path, bad_ids_path)


def test_validate_embedding_args_requires_all_four_or_none(tmp_path: Path) -> None:
    p = tmp_path / "a.npy"
    # All None -> OK (False: semantic disabled)
    assert validate_embedding_args(None, None, None, None) is False
    # All four provided -> OK (True: semantic enabled)
    assert validate_embedding_args(p, p, p, p) is True
    # Only pool embeddings (eval missing) -> ValueError
    with pytest.raises(ValueError, match="eval"):
        validate_embedding_args(p, p, None, None)
    # Only eval embeddings (pool missing) -> ValueError
    with pytest.raises(ValueError, match="pool"):
        validate_embedding_args(None, None, p, p)
    # Missing IDs file -> ValueError
    with pytest.raises(ValueError):
        validate_embedding_args(p, None, p, p)
    with pytest.raises(ValueError):
        validate_embedding_args(p, p, p, None)


def test_check_decontamination_manual_exclude_ids() -> None:
    eval_records = [
        {"id": "math500_tr:0138", "source_file": "math500_tr.jsonl", "question": "Tamamen farklı metin.", "gold": "1"},
    ]
    candidates = [
        {"id": "barandinho_dapo_math:13978", "question": "Alakasız görünse de elle dışlanan soru.", "gold": "2"},
        {"id": "barandinho_dapo_math:99999", "question": "Temiz soru burada yer alıyor.", "gold": "3"},
    ]
    cfg = {
        "ngram_size": 13,
        "manual_exclude_ids": {
            "barandinho_dapo_math:13978": "math500_tr:0138",
        },
    }
    clean, flagged, stats = check_decontamination(candidates, eval_records, cfg)
    assert [r["id"] for r in clean] == ["barandinho_dapo_math:99999"]
    assert [r["id"] for r in flagged] == ["barandinho_dapo_math:13978"]
    assert flagged[0]["decontam_reason"] == "manual_review"
    assert flagged[0]["decontam_eval_id"] == "math500_tr:0138"
    assert stats["flagged_total"] == 1
    assert stats["flagged_manual_review"] == 1
