"""Structural tests for notebooks/kaggle_eval.ipynb (no GPU/network required)."""

from __future__ import annotations

import json
import re
from pathlib import Path


def test_kaggle_eval_notebook_structure_and_rules() -> None:
    nb_path = Path("notebooks/kaggle_eval.ipynb")
    assert nb_path.is_file(), "notebooks/kaggle_eval.ipynb must exist"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 7

    code_cells = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    all_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"]
    )

    # Secrets & security checks
    assert "UserSecretsClient" in all_source
    assert "HF_TOKEN" in all_source
    assert re.search(r"hf_[A-Za-z0-9]{20,}", all_source) is None  # No hardcoded HF token

    # Install vllm first, do NOT force-upgrade transformers separately; warn & stop if <5
    install_cells = [c for c in code_cells if "pip install" in c]
    assert install_cells, "Expected a pip install cell"
    install_src = "\n".join(install_cells)
    assert "pip install -q vllm" in install_src
    assert '--upgrade "transformers>=5"' not in install_src
    assert "--upgrade transformers" not in install_src
    assert "transformers.__version__" in all_source
    assert "vllm.__version__" in all_source
    assert "attention" in all_source.lower()

    # 20-question smoke test must run BEFORE full GSM8K-TR / MATH-500-TR evaluation
    smoke_pos = all_source.find("run_evaluation(smoke_cfg")
    gsm_full_pos = all_source.find("run_evaluation(gsm8k_cfg")
    math_full_pos = all_source.find("run_evaluation(math500_cfg")
    assert "limit=20" in all_source
    assert 0 <= smoke_pos < gsm_full_pos < math_full_pos

    # Smoke20 guard rails (acc in [0.35, 0.85], truncated_rate <= 0.20) & MLX reference check
    assert "0.35" in all_source
    assert "0.85" in all_source
    assert "0.20" in all_source or "0.2" in all_source
    assert "mlx_smoke20_reference.json" in all_source
    assert "math-verify" in install_src

    # Committed MLX 20-question reference file must exist and have 20 items
    ref_path = Path("reports/mlx_smoke20_reference.json")
    assert ref_path.is_file()
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    assert len(ref_data["items"]) == 20
    for item in ref_data["items"]:
        assert "id" in item and "pred" in item and "gold" in item

    # 2xT4 configuration & required datasets
    assert "half" in all_source
    assert "tensor_parallel_size" in all_source
    assert "gsm8k_tr" in all_source
    assert "math500_tr" in all_source
    assert "repetition_penalty" in all_source
    assert "outputs" in all_source
    assert '"git", "clone"' in all_source or "git clone" in all_source
