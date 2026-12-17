"""TDD tests for offline rescoring (scripts/rescore.py) and MATH level/subject breakdowns."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bilgecot.eval.rescore import compute_matched_subset_comparison, rescore_run
from bilgecot.report import render_baseline_markdown


def test_rescore_run_regrades_expr_and_adds_math_breakdowns(tmp_path: Path) -> None:
    # Create mini MATH dataset with level and subject metadata
    ds_path = tmp_path / "math_mini.jsonl"
    ds_rows = [
        {
            "id": "math500_tr:0000",
            "question": "Q1",
            "gold": r"3 \sqrt{5}",
            "answer_type": "expr",
            "level": "2",
            "subject": "Algebra",
        },
        {
            "id": "math500_tr:0001",
            "question": "Q2",
            "gold": r"\text{east}",
            "answer_type": "expr",
            "level": "3",
            "subject": "Geometry",
        },
        {
            "id": "math500_tr:0002",
            "question": "Q3",
            "gold": r"(5,\infty)",
            "answer_type": "expr",
            "level": "2",
            "subject": "Algebra",
        },
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")

    run_dir = tmp_path / "math_run"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "run_id": "math_run",
                "git_hash": "abc1234",
                "seed": 0,
                "config": {
                    "dataset_path": str(ds_path),
                    "dataset_name": "math500_tr",
                    "answer_type": "expr",
                    "prompt_mode": "math_fewshot",
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "math_run",
                "model_name": "Bilge-9B-base (4-shot)",
                "backend": "vllm",
                "dataset_name": "math500_tr",
                "repetition_penalty": 1.0,
                "seed": 0,
                "git_hash": "abc1234",
                "metrics": {"num_questions": 3, "acc": 0.3333},
            }
        ),
        encoding="utf-8",
    )
    # Old generations where Q1 was wrongly scored True, Q2 and Q3 wrongly scored False
    gens = [
        {
            "id": "math500_tr:0000",
            "question": "Q1",
            "gold": r"3 \sqrt{5}",
            "answer_type": "expr",
            "samples": [
                {
                    "sample_idx": 0,
                    "text": r"Cevap: 3\sqrt{14}",
                    "pred": r"3\sqrt{14}",
                    "correct": True,  # old false positive!
                    "num_tokens": 20,
                    "finish_reason": "stop",
                }
            ],
        },
        {
            "id": "math500_tr:0001",
            "question": "Q2",
            "gold": r"\text{east}",
            "answer_type": "expr",
            "samples": [
                {
                    "sample_idx": 0,
                    "text": "Cevap: doğu",
                    "pred": "doğu",
                    "correct": False,  # old false negative!
                    "num_tokens": 15,
                    "finish_reason": "stop",
                }
            ],
        },
        {
            "id": "math500_tr:0002",
            "question": "Q3",
            "gold": r"(5,\infty)",
            "answer_type": "expr",
            "samples": [
                {
                    "sample_idx": 0,
                    "text": "Cevap: (5, ∞)",
                    "pred": "(5, ∞)",
                    "correct": False,  # old false negative!
                    "num_tokens": 18,
                    "finish_reason": "stop",
                }
            ],
        },
    ]
    (run_dir / "generations.jsonl").write_text(
        "\n".join(json.dumps(g, ensure_ascii=False) for g in gens) + "\n",
        encoding="utf-8",
    )

    updated = rescore_run(run_dir, compute_tr_ratio=False)
    assert "rescored_at" in updated
    assert updated["previous_acc"] == pytest.approx(0.3333)
    # Now Q1=False, Q2=True, Q3=True -> 2/3
    assert updated["metrics"]["acc"] == pytest.approx(2 / 3)
    assert updated["metrics"]["by_level"]["2"]["n"] == 2
    assert updated["metrics"]["by_level"]["2"]["correct"] == 1
    assert updated["metrics"]["by_level"]["3"]["correct"] == 1
    assert updated["metrics"]["by_subject"]["Algebra"]["n"] == 2
    assert updated["metrics"]["by_subject"]["Geometry"]["correct"] == 1

    # Verify summary.json on disk contains rescored_at and renders nicely in baseline.md
    on_disk = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert "rescored_at" in on_disk
    md = render_baseline_markdown([on_disk])
    assert "Seviye" in md
    assert "Konu" in md
    assert "Algebra" in md
    assert "Geometry" in md


def test_compute_matched_subset_comparison(tmp_path: Path) -> None:
    sub = tmp_path / "sub.jsonl"
    full = tmp_path / "full.jsonl"
    sub.write_text(
        "\n".join(
            [
                json.dumps({"id": "g:1", "gold": "10", "samples": [{"pred": "10", "correct": True}]}),
                json.dumps({"id": "g:2", "gold": "20", "samples": [{"pred": "19", "correct": False}]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    full.write_text(
        "\n".join(
            [
                json.dumps({"id": "g:1", "gold": "10", "samples": [{"pred": "10", "correct": True}]}),
                json.dumps({"id": "g:2", "gold": "20", "samples": [{"pred": "20", "correct": True}]}),
                json.dumps({"id": "g:3", "gold": "30", "samples": [{"pred": "30", "correct": True}]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    comp = compute_matched_subset_comparison(sub, full)
    assert comp["matched_count"] == 2
    assert comp["left_correct"] == 1
    assert comp["right_correct"] == 2
    assert comp["same_pred"] == 1


def test_rescore_run_without_meta_or_summary_discovers_config_by_run_id(tmp_path: Path) -> None:
    ds_path = tmp_path / "math_mini.jsonl"
    ds_path.write_text(
        json.dumps(
            {
                "id": "math500_tr:0000",
                "question": "Q1",
                "gold": "10",
                "answer_type": "expr",
                "level": "1",
                "subject": "Algebra",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "qwen_math.yaml").write_text(
        "\n".join(
            [
                'run_id: "qwen_test_math_run"',
                'model_name: "Qwen3-8B-Base (4-shot)"',
                'backend: "vllm"',
                'dataset_name: "math500_tr"',
                f'dataset_path: "{ds_path}"',
                'prompt_mode: "math_fewshot"',
                'answer_type: "expr"',
                "max_new_tokens: 512",
                "temperature: 0.0",
                "repetition_penalty: 1.0",
                "seed: 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Directory has ONLY generations.jsonl — no meta.json, no summary.json!
    run_dir = tmp_path / "outputs" / "qwen_test_math_run"
    run_dir.mkdir(parents=True)
    (run_dir / "generations.jsonl").write_text(
        json.dumps(
            {
                "id": "math500_tr:0000",
                "question": "Q1",
                "gold": "10",
                "samples": [
                    {
                        "sample_idx": 0,
                        "text": "Cevap: %10",
                        "pred": "%10",
                        "correct": False,
                        "num_tokens": 12,
                        "finish_reason": "stop",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = rescore_run(run_dir, config_dir=cfg_dir, compute_tr_ratio=False)
    assert summary["run_id"] == "qwen_test_math_run"
    assert summary["model_name"] == "Qwen3-8B-Base (4-shot)"
    assert summary["backend"] == "vllm"
    assert summary["dataset_name"] == "math500_tr"
    assert summary["max_new_tokens"] == 512
    assert "rescored_at" in summary
    assert summary["metrics"]["acc"] == pytest.approx(1.0)
    assert summary["metrics"]["by_level"]["1"]["correct"] == 1
    assert summary["metrics"]["by_subject"]["Algebra"]["correct"] == 1
    assert (run_dir / "summary.json").is_file()
