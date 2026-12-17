"""Structural tests for notebooks/kaggle_eval.ipynb and Kaggle 2xT4 eval configs."""

from __future__ import annotations

import json
import re
from pathlib import Path


def test_kaggle_eval_notebook_structure_and_rules() -> None:
    nb_path = Path("notebooks/kaggle_eval.ipynb")
    assert nb_path.is_file(), "notebooks/kaggle_eval.ipynb must exist"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 6

    code_cells = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    code_source = "\n".join(code_cells)
    all_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"]
    )

    # Secrets & security checks (HF_TOKEN via Kaggle Secrets only; no login() call)
    assert "UserSecretsClient" in code_source
    assert "HF_TOKEN" in code_source
    assert "login(" not in code_source
    assert re.search(r"hf_[A-Za-z0-9]{20,}", all_source) is None  # No hardcoded HF token

    # Install vllm first, do NOT force-upgrade transformers; no datasets; huggingface_hub>=2.0.0
    pip_lines = [
        line.strip()
        for c in code_cells
        for line in c.splitlines()
        if "pip install" in line and not line.strip().startswith("#")
    ]
    assert pip_lines, "Expected pip install commands"
    install_src = "\n".join(pip_lines)
    assert "pip install -q vllm" in install_src
    assert '"huggingface_hub>=2.0.0"' in install_src
    assert "datasets" not in install_src
    assert '--upgrade "transformers>=5"' not in install_src
    assert "--upgrade transformers" not in install_src
    assert "math-verify" in install_src
    assert "transformers.__version__" in all_source
    assert "vllm.__version__" in all_source
    assert "attention" in all_source.lower()

    # Kaggle path imports & PYTHONPATH=src for CLI invocations
    assert 'sys.path.insert(0, f"{REPO_DIR}/src")' in all_source
    assert "PYTHONPATH=src" in all_source

    # Separate subprocess per model: --limit 20 smoke -> guard -> --resume full runs
    assert "scripts/run_eval.py" in all_source
    assert '"--limit", "20"' in all_source
    assert '"--resume"' in all_source
    assert "VLLMBackend(" not in all_source  # Never instantiate multiple LLMs in-process
    assert "RUN_BILGE = False" in all_source
    assert "ONLY_MODELS = []" in code_source
    assert "except subprocess.CalledProcessError" in code_source
    assert "BAŞARISIZ:" in code_source
    assert "subprocess.Popen" in code_source
    assert "subprocess.log" in code_source
    assert "sys.stderr.write(line)" in code_source
    assert "log_fh.write(line)" in code_source
    assert "max_lines=60" in code_source
    assert "finally:" in code_source
    assert "sync_outputs_to_working()" in code_source
    assert "Başarılı modeller:" in code_source
    assert "Atlanan / başarısız modeller:" in code_source
    assert "smoke_acc < 0.35 or smoke_trunc > 0.20" in code_source
    assert "smoke_acc > 0.85" in code_source
    assert "UYARI: beklenenden yüksek, puanlamayı kontrol et" in code_source
    assert "continue" in code_source
    assert "mlx_smoke20_reference.json" in all_source

    # Committed MLX 20-question reference file must exist and have 20 items
    ref_path = Path("reports/mlx_smoke20_reference.json")
    assert ref_path.is_file()
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    assert len(ref_data["items"]) == 20
    for item in ref_data["items"]:
        assert "id" in item and "pred" in item and "gold" in item

    # MODELS list includes comparison configs (qwen35_9b_base excluded by default; config kept on disk)
    assert "MODELS = [" in all_source
    assert "qwen35_9b_base" not in code_source
    for cfg_name in (
        "qwen3_8b_base_gsm8k_kaggle_2xt4.yaml",
        "qwen3_8b_base_math500_kaggle_2xt4.yaml",
        "kts_bilge_9b_reasoning_gsm8k_kaggle_2xt4.yaml",
        "kts_bilge_9b_reasoning_math500_kaggle_2xt4.yaml",
    ):
        assert cfg_name in all_source

    # 2xT4 configuration & required datasets
    assert "half" in all_source
    assert "tensor_parallel_size" in all_source
    assert "gsm8k_tr" in all_source
    assert "math500_tr" in all_source
    assert "repetition_penalty" in all_source
    assert "outputs" in all_source
    assert '"git", "clone"' in all_source or "git clone" in all_source


def test_kaggle_comparison_configs_protocol_and_unique_run_ids() -> None:
    from bilgecot.eval.run_eval import load_eval_config

    cfg_dir = Path("configs/eval")
    kaggle_files = sorted(cfg_dir.glob("*_kaggle_2xt4.yaml"))
    assert len(kaggle_files) == 8  # 4 models x 2 datasets

    run_ids: set[str] = set()
    for path in kaggle_files:
        cfg = load_eval_config(path)
        assert cfg["run_id"] not in run_ids
        run_ids.add(cfg["run_id"])
        assert float(cfg["repetition_penalty"]) == 1.0
        assert cfg["backend"] == "vllm"
        bk = cfg["backend_kwargs"]
        assert bk["dtype"] == "half"
        assert bk["tensor_parallel_size"] == 2
        assert bk["generation_config"] == "vllm"

        if "kts_bilge_9b_reasoning" in path.name:
            assert cfg["prompt_mode"] == "chat_think"
            assert cfg["chat_template"] == "model"
            assert int(cfg["max_new_tokens"]) == 4096
            assert cfg["enable_thinking"] is True
        elif "math500" in path.name:
            assert cfg["prompt_mode"] == "math_fewshot"
            assert cfg["answer_type"] == "expr"
            assert cfg["add_bos"] is True
        else:
            assert cfg["prompt_mode"] == "base_fewshot"
            assert cfg["add_bos"] is True
