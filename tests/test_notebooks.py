"""Structural tests for notebooks/kaggle_eval.ipynb and Kaggle 2xT4 eval configs."""

from __future__ import annotations

import ast
import inspect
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


def test_kaggle_pool_filters_notebook_structure_and_rules() -> None:
    nb_path = Path("notebooks/kaggle_pool_filters.ipynb")
    assert nb_path.is_file(), "notebooks/kaggle_pool_filters.ipynb must exist"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5

    code_cells = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    code_source = "\n".join(code_cells)
    all_source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])

    # Security & secrets
    assert "UserSecretsClient" in code_source
    assert "HF_TOKEN" in code_source
    assert re.search(r"hf_[A-Za-z0-9]{20,}", all_source) is None

    # Config check: configs/pool.yaml defines embedding settings (single source of truth)
    from bilgecot.data.pool import load_yaml_config

    pool_cfg = load_yaml_config("configs/pool.yaml")
    emb_cfg = pool_cfg["embedding"]
    assert emb_cfg["model_id"] == "BILGEM-AI/Bilge-embedding-1B"
    assert emb_cfg["prompt_name"] == "sts"
    assert emb_cfg["max_seq_length"] == 512
    assert emb_cfg["batch_size"] == 16
    assert emb_cfg["trust_remote_code"] is True

    # Stage 1: Pool embeddings via Bilge-embedding-1B ("sts"); YKS never uploaded to Kaggle
    assert "BILGEM-AI/Bilge-embedding-1B" in all_source
    assert '"sts"' in all_source or "'sts'" in all_source
    assert "load_yaml_config" in code_source
    assert '["embedding"]' in code_source or ".get(\"embedding\")" in code_source or ".get('embedding')" in code_source
    assert "EMB_TRUST_REMOTE_CODE" in code_source
    assert "trust_remote_code=EMB_TRUST_REMOTE_CODE" in code_source
    assert "emb_model.max_seq_length = EMB_MAX_SEQ_LENGTH" in code_source
    assert "batch_size=EMB_BATCH_SIZE" in code_source
    assert "prompt_name=EMB_PROMPT_NAME" in code_source
    assert "batch_size=32" not in code_source
    assert "np.isfinite(" in code_source
    assert "pool_truncated_count" in code_source
    assert "eval_truncated_count" in code_source
    assert "emb_model.tokenizer" in code_source
    assert "pool_embeddings.npy" in all_source
    assert "pool_embedding_ids.json" in all_source
    assert "yks" in all_source.lower()

    # Stage 1b: Public eval embeddings (data/eval/*.jsonl EXCLUDING yks) with strict YKS guard
    assert "eval_embeddings.npy" in code_source
    assert "eval_embedding_ids.json" in code_source
    assert "PUBLIC_EVAL_DIR" in code_source
    # Must explicitly refuse any path containing 'yks' and never reference data/eval/yks for upload/load
    assert '"yks" in' in code_source.lower() or "'yks' in" in code_source.lower()
    assert "raise RuntimeError" in code_source
    assert "data/eval/yks" not in code_source

    # Stage 2: Easy filter (Bilge-9B-base, direct_answer 5-shot, greedy, max_tokens=16, rp=1.0, vllm)
    assert "BILGEM-AI/Bilge-9B-base" in all_source
    assert "repetition_penalty=1.0" in code_source
    assert 'generation_config="vllm"' in code_source
    assert "max_tokens=16" in code_source
    assert "easy_flags.jsonl" in all_source

    # AST check: every build_prompt(...) call must match real build_prompt signature and use mode="direct_answer"
    from bilgecot.eval.prompts import build_prompt

    valid_params = set(inspect.signature(build_prompt).parameters.keys())
    build_prompt_calls: list[ast.Call] = []
    for cell_src in code_cells:
        cleaned_lines = [
            "" if ln.lstrip().startswith("!") else ln for ln in cell_src.splitlines()
        ]
        tree = ast.parse("\n".join(cleaned_lines))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
                if name == "build_prompt":
                    build_prompt_calls.append(node)
    assert build_prompt_calls, "Expected at least one build_prompt(...) call in notebook"
    used_direct_mode = False
    for call in build_prompt_calls:
        for kw in call.keywords:
            assert kw.arg in valid_params, f"Invalid keyword arg {kw.arg!r} for build_prompt"
            if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and kw.value.value == "direct_answer":
                used_direct_mode = True
    assert used_direct_mode, 'Notebook must call build_prompt(..., mode="direct_answer")'

    # Direct-answer stopping & extraction prefix ("Cevap: " + gen)
    assert 'stop=["\\n"]' in code_source or "stop=['\\n']" in code_source
    assert '"Cevap: " +' in code_source or "'Cevap: ' +" in code_source or 'f"Cevap: {' in code_source

    # Easy filter must run ONLY on pool_role == "main" and use WebInstruct-tolerant compare_answers
    assert 'pool_role' in code_source
    assert '== "main"' in code_source or "== 'main'" in code_source
    assert "compare_answers(" in code_source
    assert "webinstruct_rel_tol" in code_source or "rel_tol=" in code_source

    # Dynamic /kaggle/input discovery via _find_one(name) using rglob (exact 1 match else RuntimeError)
    assert "/kaggle/input" in code_source
    assert "def _find_one(" in code_source
    assert "KAGGLE_INPUT_ROOT.rglob(" in code_source
    assert "len(matches) != 1" in code_source
    assert 'POOL_INPUT = _find_one("pool_questions_for_kaggle.jsonl")' in code_source
    assert 'PUBLIC_EVAL_DIR = _find_one("gsm8k_tr.jsonl").parent' in code_source
    assert "bilge-pool-v1" not in code_source
    assert "bilge-public-eval" not in code_source
    assert "len(eval_records) == 0" in code_source or "not eval_records" in code_source

    # Install line must include datasketch (used by bilgecot.data.pool)
    pip_lines = [
        line.strip()
        for c in code_cells
        for line in c.splitlines()
        if "pip install" in line and not line.strip().startswith("#")
    ]
    assert "datasketch" in "\n".join(pip_lines)

    # Final summary cell: produced files, row counts, truncation counts, and domain x source easy-rate breakdown
    last_code_cell = code_cells[-1]
    assert "pool_embeddings.npy" in last_code_cell
    assert "eval_embeddings.npy" in last_code_cell
    assert "easy_flags.jsonl" in last_code_cell
    assert "pool_truncated_count" in last_code_cell
    assert "eval_truncated_count" in last_code_cell
    assert "domain" in last_code_cell and "source" in last_code_cell


def test_all_third_party_imports_declared_in_pyproject_or_notebooks() -> None:
    """Every third-party import in src/bilgecot/ must be a DIRECT pyproject dependency.

    Each notebook's imports must be in pyproject.toml dependencies or that SAME notebook's pip lines.
    """
    import importlib.metadata as md
    import sys
    import tomllib

    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    raw_deps = pyproject["project"]["dependencies"]

    def _norm_pkg(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower().strip()

    # Direct pyproject deps ONLY (used strictly for src/bilgecot)
    direct_pkgs: set[str] = set()
    for dep in raw_deps:
        pkg = re.split(r"[\s\[;<>=!~]", dep, maxsplit=1)[0]
        if pkg:
            direct_pkgs.add(_norm_pkg(pkg))

    # Direct + transitive non-extra deps (allowed alongside each notebook's OWN pip lines)
    pyproject_with_transitive: set[str] = set(direct_pkgs)
    queue: list[str] = list(direct_pkgs)
    seen_meta: set[str] = set()
    while queue:
        cur = queue.pop()
        if cur in seen_meta:
            continue
        seen_meta.add(cur)
        try:
            reqs = md.requires(cur) or []
        except md.PackageNotFoundError:
            continue
        for req in reqs:
            if "extra ==" in req or "extra==" in req:
                continue
            rpkg = re.split(r"[\s\[;<>=!~]", req, maxsplit=1)[0]
            if rpkg:
                rn = _norm_pkg(rpkg)
                if rn not in pyproject_with_transitive:
                    pyproject_with_transitive.add(rn)
                    queue.append(rn)

    # Collect imports and pip packages PER notebook (never leak pip pkgs across notebooks)
    per_nb_pip: dict[str, set[str]] = {}
    nb_imports: dict[str, set[str]] = {}
    for nb_path in sorted(Path("notebooks").glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        mods: set[str] = set()
        pip_pkgs: set[str] = set()
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            for line in src.splitlines():
                ls = line.strip()
                if "pip install" in ls and not ls.startswith("#"):
                    for tok in re.findall(r'"([^"]+)"|\'([^\']+)\'|([^\s]+)', ls.split("pip install", 1)[1]):
                        raw_tok = tok[0] or tok[1] or tok[2]
                        if not raw_tok or raw_tok.startswith("-"):
                            continue
                        pkg = re.split(r"[\s\[;<>=!~]", raw_tok, maxsplit=1)[0]
                        if pkg:
                            pip_pkgs.add(_norm_pkg(pkg))
            cleaned = "\n".join(
                (ln[: len(ln) - len(ln.lstrip())] + "pass") if ln.lstrip().startswith("!") else ln
                for ln in src.splitlines()
            )
            tree = ast.parse(cleaned)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.add(alias.name.split(".", 1)[0])
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mods.add(node.module.split(".", 1)[0])
        per_nb_pip[nb_path.name] = pip_pkgs
        nb_imports[nb_path.name] = mods

    src_imports: set[str] = set()
    for py_path in sorted(Path("src/bilgecot").rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    src_imports.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                src_imports.add(node.module.split(".", 1)[0])

    exempt = set(sys.stdlib_module_names) | {
        "bilgecot",
        "kaggle_secrets",
        "vllm",
        "torch",
        "mlx",
        "mlx_lm",
    }
    import_to_dist = {
        "yaml": "pyyaml",
        "math_verify": "math-verify",
        "lingua": "lingua-language-detector",
        "sentence_transformers": "sentence-transformers",
        "huggingface_hub": "huggingface-hub",
        "mlx_lm": "mlx-lm",
    }

    assert "pyarrow" in direct_pkgs
    assert "sympy" in direct_pkgs

    missing: list[str] = []
    # 1. src/bilgecot imports MUST be DIRECT dependencies in pyproject.toml (no transitive credit)
    for mod in sorted(src_imports):
        if mod in exempt or mod.startswith("_"):
            continue
        dist = _norm_pkg(import_to_dist.get(mod, mod))
        if dist not in direct_pkgs:
            missing.append(f"src/bilgecot (direct dep required): {mod} (expected dist {dist!r})")

    # 2. Each notebook's imports must be in pyproject.toml OR that SAME notebook's pip install lines
    for nb_name, mods in sorted(nb_imports.items()):
        allowed = pyproject_with_transitive | per_nb_pip[nb_name]
        for mod in sorted(mods):
            if mod in exempt or mod.startswith("_"):
                continue
            dist = _norm_pkg(import_to_dist.get(mod, mod))
            if dist not in allowed:
                missing.append(f"{nb_name}: {mod} (expected dist {dist!r})")

    assert not missing, "Undeclared third-party imports:\n" + "\n".join(missing)


def test_kaggle_sft_notebook_structure_and_rules() -> None:
    nb_path = Path("notebooks/kaggle_sft.ipynb")
    assert nb_path.is_file(), "notebooks/kaggle_sft.ipynb must exist"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5

    # Every cell output must be empty
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            assert cell.get("outputs") == [], f"Cell {idx} must have empty outputs"
            assert cell.get("execution_count") is None

    code_cells = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    code_source = "\n".join(code_cells)
    all_source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])

    # Security & secrets: HF_TOKEN via Kaggle Secrets only; NO HF push; NO login()
    assert "UserSecretsClient" in code_source
    assert "HF_TOKEN" in code_source
    assert "login(" not in code_source
    assert "push_to_hub" not in all_source
    assert "SFTTrainer" not in all_source
    assert re.search(r"hf_[A-Za-z0-9]{20,}", all_source) is None

    # Config knobs & subprocess execution
    assert "BRANCH =" in code_source
    assert "MODE =" in code_source
    assert "SUBSET =" in code_source
    assert 'RUN_ID = f"{SUBSET}_{ENGINE}_{MODE}"' in code_source
    assert "scripts/train_sft_kaggle.py" in code_source
    assert "--tokenizer-dir" in code_source
    assert "tokenizer_manifest.json" in code_source or '/ "tokenizer"' in code_source or '"tokenizer"' in code_source
    assert 'PYTHONPATH="src"' in code_source or "PYTHONPATH=src" in code_source
    assert "subprocess" in code_source
    assert "/kaggle/input" in code_source
    assert "/kaggle/working" in code_source
    assert "--resume" in code_source
    assert "checkpoint-" in code_source
    assert "trainer_state.json" in code_source
    assert '"partial"' in code_source
    assert "manifest.json" in code_source
    assert "run.json" in code_source
    assert "metrics.jsonl" in code_source
    assert "transformers.__version__" in code_source

