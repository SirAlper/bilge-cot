"""Unit tests for Faz 6a training & packaging scripts (no real model loading or training)."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def _code_names_and_imports(src: str) -> tuple[set[str], set[str], set[str]]:
    """Return (top_level_imports, all_imports, referenced_names_and_attrs) from AST."""
    tree = ast.parse(src)
    top_imports: set[str] = set()
    all_imports: set[str] = set()
    names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top_imports.add(alias.name.split(".", 1)[0])
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top_imports.add(stmt.module.split(".", 1)[0])
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                all_imports.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            all_imports.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
    return top_imports, all_imports, names

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_sft_configs_match_required_hyperparameters() -> None:
    smoke = yaml.safe_load(Path("configs/sft/smoke_mlx.yaml").read_text(encoding="utf-8"))
    assert smoke["max_len"] == 1024
    assert smoke["batch_size"] == 1
    assert smoke["iters"] == 20
    assert smoke["grad_checkpoint"] is True
    assert smoke["num_layers"] == 8
    assert smoke["lora_rank"] == 8
    assert float(smoke["learning_rate"]) == pytest.approx(1e-4)
    assert smoke["seed"] == 0
    assert float(smoke["repetition_penalty"]) == 1.0
    assert smoke["max_minutes"] == 10

    kq = yaml.safe_load(Path("configs/sft/kaggle_qlora.yaml").read_text(encoding="utf-8"))
    assert kq["engine"] == "unsloth"
    assert kq["quantization"]["bnb_4bit_quant_type"] == "nf4"
    assert kq["quantization"]["bnb_4bit_use_double_quant"] is True
    assert kq["quantization"]["compute_dtype"] == "float16"
    assert kq["lora"]["r"] == 32
    assert kq["lora"]["alpha"] == 64
    assert kq["lora"]["dropout"] == 0.0
    assert "lm_head" not in kq["lora"]["target_modules"]
    assert set(kq["lora"]["target_modules"]) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    assert kq["lora"]["trainable_token_indices"] == []
    assert kq["train"]["per_device_train_batch_size"] == 1
    assert kq["train"]["gradient_accumulation_steps"] == 16
    assert kq["train"]["num_train_epochs"] == 3
    assert float(kq["train"]["learning_rate"]) == pytest.approx(2e-4)
    assert kq["train"]["lr_scheduler_type"] == "cosine"
    assert float(kq["train"]["warmup_ratio"]) == pytest.approx(0.03)
    assert kq["train"]["max_len"] == 4096
    assert kq["train"]["packing"] is False
    assert kq["train"]["gradient_checkpointing"] is True
    assert kq["train"]["save_steps"] == 20
    assert kq["train"]["save_total_limit"] == 2
    assert kq["train"]["report_to"] == "none"
    assert kq["train"]["max_consecutive_nonfinite_grad"] == 10
    assert float(kq["max_hours"]) == pytest.approx(8.0)


def test_train_sft_kaggle_lazy_imports_and_no_hf_push() -> None:
    script_path = Path("scripts/train_sft_kaggle.py")
    src = script_path.read_text(encoding="utf-8")
    top_imports, _all_imports, names = _code_names_and_imports(src)
    # No HF push code anywhere
    assert "push_to_hub" not in src
    assert "HfApi" not in src
    assert "SFTTrainer" not in names
    assert "SFTTrainer" not in _all_imports
    # CUDA_VISIBLE_DEVICES set before any torch import
    assert "CUDA_VISIBLE_DEVICES" in src
    # Heavy libs must NOT be imported at module top level
    import train_sft_kaggle

    for pkg in ("peft", "bitsandbytes", "unsloth", "accelerate", "torch"):
        assert pkg not in top_imports

    # Test pure helpers
    collator = train_sft_kaggle.MaskedCausalLMCollator(pad_token_id=2)
    batch = collator(
        [
            {"input_ids": [0, 10, 11, 1], "labels": [-100, -100, 11, 1], "attention_mask": [1, 1, 1, 1]},
            {"input_ids": [0, 12, 1], "labels": [-100, 12, 1], "attention_mask": [1, 1, 1]},
        ],
        as_tensors=False,
    )
    assert batch["input_ids"][1] == [0, 12, 1, 2]
    assert batch["labels"][1] == [-100, 12, 1, -100]
    assert batch["attention_mask"][1] == [1, 1, 1, 0]

    # verify_model_config checks rope_theta, vocab_size, tie_word_embeddings, transformers>=5
    good_cfg = SimpleNamespace(
        vocab_size=144000,
        tie_word_embeddings=False,
        rope_theta=1000000,
    )
    info = train_sft_kaggle.verify_model_config(good_cfg, transformers_version="5.1.0")
    assert info["vocab_size"] == 144000
    assert info["rope_theta"] == 1000000

    with pytest.raises(ValueError, match="transformers"):
        train_sft_kaggle.verify_model_config(good_cfg, transformers_version="4.51.0")
    with pytest.raises(ValueError, match="vocab"):
        train_sft_kaggle.verify_model_config(
            SimpleNamespace(vocab_size=151936, tie_word_embeddings=False, rope_theta=1000000),
            transformers_version="5.1.0",
        )
    with pytest.raises(ValueError, match="rope_theta"):
        train_sft_kaggle.verify_model_config(
            SimpleNamespace(vocab_size=144000, tie_word_embeddings=False, rope_theta=10000),
            transformers_version="5.1.0",
        )
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        train_sft_kaggle.verify_model_config(
            SimpleNamespace(vocab_size=144000, tie_word_embeddings=True, rope_theta=1000000),
            transformers_version="5.1.0",
        )

    # Longest N selector & hour estimator
    exs = [{"id": f"e{i}", "input_ids": [0] * (i + 1)} for i in range(20)]
    longest = train_sft_kaggle.select_longest_examples(exs, n=4)
    assert [len(x["input_ids"]) for x in longest] == [20, 19, 18, 17]

    est = train_sft_kaggle.estimate_subset_hours(1000.0, {"S1K-mid": 2_400_000}, epochs=3)
    assert est["S1K-mid"] == pytest.approx(2.0)


def test_train_sft_kaggle_resume_metadata_and_latest_checkpoint(tmp_path: Path) -> None:
    import train_sft_kaggle

    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    assert train_sft_kaggle.find_latest_valid_checkpoint(run_dir) is None

    # Create valid checkpoints + one incomplete dir without trainer_state.json
    (run_dir / "checkpoint-20").mkdir()
    (run_dir / "checkpoint-20" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (run_dir / "checkpoint-40").mkdir()
    (run_dir / "checkpoint-40" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (run_dir / "checkpoint-60").mkdir()  # missing trainer_state.json -> ignored!

    latest = train_sft_kaggle.find_latest_valid_checkpoint(run_dir)
    assert latest is not None and latest.name == "checkpoint-40"

    (run_dir / "run.json").write_text(
        json.dumps({"config_sha256": "aaa", "data_sha256": "bbb", "mode": "train", "engine": "peft"}),
        encoding="utf-8",
    )
    train_sft_kaggle.validate_resume_metadata(run_dir, config_sha="aaa", data_sha="bbb", mode="train", engine="peft")
    with pytest.raises(ValueError, match="config"):
        train_sft_kaggle.validate_resume_metadata(run_dir, config_sha="ccc", data_sha="bbb", mode="train", engine="peft")
    with pytest.raises(ValueError, match="data|SHA"):
        train_sft_kaggle.validate_resume_metadata(run_dir, config_sha="aaa", data_sha="zzz", mode="train", engine="peft")
    with pytest.raises(ValueError, match="mode"):
        train_sft_kaggle.validate_resume_metadata(run_dir, config_sha="aaa", data_sha="bbb", mode="smoke", engine="peft")
    with pytest.raises(ValueError, match="engine"):
        train_sft_kaggle.validate_resume_metadata(run_dir, config_sha="aaa", data_sha="bbb", mode="train", engine="unsloth")


def test_unsloth_imported_before_transformers_and_peft() -> None:
    src = Path("scripts/train_sft_kaggle.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    run_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_trainer")
    unsloth_line = None
    tf_line = None
    for node in ast.walk(run_fn):
        if isinstance(node, ast.Import) and any(a.name == "unsloth" for a in node.names):
            unsloth_line = node.lineno if unsloth_line is None else min(unsloth_line, node.lineno)
        if isinstance(node, ast.ImportFrom) and node.module == "transformers":
            tf_line = node.lineno if tf_line is None else min(tf_line, node.lineno)
    assert unsloth_line is not None and tf_line is not None
    assert unsloth_line < tf_line, "unsloth MUST be imported before transformers inside _run_trainer"


def test_chunked_masked_lm_loss_matches_unchunked_and_saves_memory() -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    import train_sft_kaggle

    torch.manual_seed(0)
    bsz, seq, hidden, vocab = 2, 64, 32, 256
    h_ref = torch.randn(bsz, seq, hidden, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)

    lm_ref = torch.nn.Linear(hidden, vocab, bias=False)
    lm_chk = torch.nn.Linear(hidden, vocab, bias=False)
    lm_chk.load_state_dict(lm_ref.state_dict())

    labels = torch.randint(0, vocab, (bsz, seq))
    labels[:, :16] = -100

    # Reference unchunked CE
    ref_logits = lm_ref(h_ref[:, :-1, :]).float()
    ref_loss = F.cross_entropy(ref_logits.reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100)
    ref_loss.backward()

    # Chunked checkpointed CE with saved_tensors_hooks measuring saved bytes
    saved_bytes = 0

    def _pack(t: "torch.Tensor"):
        nonlocal saved_bytes
        saved_bytes += t.numel() * t.element_size()
        return t

    def _unpack(t: "torch.Tensor"):
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        chk_loss = train_sft_kaggle.chunked_masked_lm_loss(h_chk, lm_chk, labels, chunk_size=16)
    chk_loss.backward()

    full_logits_bytes = bsz * (seq - 1) * vocab * 4
    assert chk_loss.item() == pytest.approx(ref_loss.item(), rel=1e-5, abs=1e-5)
    assert torch.allclose(h_chk.grad, h_ref.grad, rtol=1e-4, atol=1e-5)
    assert torch.allclose(lm_chk.weight.grad, lm_ref.weight.grad, rtol=1e-4, atol=1e-5)
    assert saved_bytes < 0.25 * full_logits_bytes, (
        f"Saved tensors ({saved_bytes} B) must be < 25% of full logits ({full_logits_bytes} B)"
    )


def test_peft_compute_loss_matches_default_trainer_grad_accum_16(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    from transformers import Trainer, TrainerCallback, TrainingArguments
    from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

    import train_sft_kaggle

    cfg = Qwen3Config(
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    m_def = Qwen3ForCausalLM(cfg)
    m_chk = Qwen3ForCausalLM(cfg)
    m_chk.load_state_dict(m_def.state_dict())

    dataset = []
    for i in range(16):
        L = 8 + (i % 5)
        inp = [0] + [(i * 7 + j) % 60 + 3 for j in range(L - 2)] + [1]
        lbl = [-100, -100, -100] + inp[3:]
        dataset.append({"input_ids": inp, "labels": lbl, "attention_mask": [1] * L})

    def _run(model, trainer_cls, subdir: str) -> dict:
        logs_out: list[dict] = []

        class _Cap(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    logs_out.append(dict(logs))

        targs = TrainingArguments(
            output_dir=str(tmp_path / subdir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            max_steps=1,
            learning_rate=1e-3,
            logging_steps=1,
            logging_nan_inf_filter=False,
            save_strategy="no",
            report_to="none",
            use_cpu=True,
            seed=0,
            remove_unused_columns=False,
        )
        trainer = trainer_cls(
            model=model,
            args=targs,
            train_dataset=dataset,
            data_collator=train_sft_kaggle.MaskedCausalLMCollator(pad_token_id=2),
            callbacks=[_Cap()],
        )
        trainer.train()
        assert logs_out, "Expected logged step metrics"
        return logs_out[0]

    def_log = _run(m_def, Trainer, "def")
    chk_log = _run(
        m_chk,
        lambda **kw: train_sft_kaggle.make_chunked_loss_trainer(engine="peft", chunk_tokens=8, **kw),
        "chk",
    )
    assert chk_log["loss"] == pytest.approx(def_log["loss"], rel=0.01)
    assert chk_log["grad_norm"] == pytest.approx(def_log["grad_norm"], rel=0.01)


def test_nan_model_stops_without_checkpoint_and_sets_failed_nan(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

    import train_sft_kaggle

    cfg = Qwen3Config(
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    base = Qwen3ForCausalLM(cfg)
    call_count = {"n": 0}
    orig_forward = base.model.forward

    def _nan_after_3(*args, **kwargs):
        call_count["n"] += 1
        out = orig_forward(*args, **kwargs)
        if call_count["n"] > 3:
            if isinstance(out, tuple):
                return (out[0] * float("nan"),) + out[1:]
            out.last_hidden_state = out.last_hidden_state * float("nan")
        return out

    base.model.forward = _nan_after_3  # type: ignore[method-assign]

    dataset = [
        {"input_ids": [0, 5, 6, 7, 1], "labels": [-100, -100, 6, 7, 1], "attention_mask": [1] * 5}
        for _ in range(8)
    ]
    run_dir = tmp_path / "nan_run"
    res = train_sft_kaggle.run_trainer_loop(
        model=base,
        train_ex=dataset,
        val_ex=dataset[:2],
        run_dir=run_dir,
        engine="peft",
        mode="train",
        subset_name="tiny",
        cfg={
            "train": {
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "num_train_epochs": 1,
                "learning_rate": 1e-3,
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.0,
                "save_steps": 2,
                "save_total_limit": 2,
                "gradient_checkpointing": False,
                "seed": 0,
                "chunked_loss_tokens": 4,
            }
        },
        c_sha="cfg",
        data_sha="dat",
        max_hours=1.0,
        max_steps_override=6,
        use_cpu=True,
        fp16=False,
        verify_cfg=False,
    )
    assert res["status"] == "failed_nan"
    assert res["nan_detected"] is True
    assert (run_dir / "checkpoint-2").is_dir()
    assert not (run_dir / "checkpoint-4").exists()
    assert "checkpoint-2" in res["last_good_ckpt"]


def test_throughput_tracker_excludes_warmup_eval_save_and_resumes() -> None:
    import train_sft_kaggle

    tr = train_sft_kaggle.ThroughputTracker(warmup_steps=2)
    # Warmup steps 1 and 2 must be excluded
    tr.record_micro_batch(total_tokens=100, trained_tokens=40)
    tr.end_step(step_elapsed_sec=10.0)
    tr.record_micro_batch(total_tokens=100, trained_tokens=40)
    tr.end_step(step_elapsed_sec=10.0)
    assert tr.total_tok_per_sec() == 0.0

    # Measured step 3: 200 tokens in 2.0s
    tr.record_micro_batch(total_tokens=120, trained_tokens=50)
    tr.record_micro_batch(total_tokens=80, trained_tokens=30)
    tr.end_step(step_elapsed_sec=2.0)
    assert tr.total_tok_per_sec() == pytest.approx(100.0)
    assert tr.trained_tok_per_sec() == pytest.approx(40.0)

    # Simulate resume from persisted state (eval/save wall time never passed to end_step)
    state = tr.to_dict()
    tr2 = train_sft_kaggle.ThroughputTracker.from_dict(state, warmup_steps=2)
    tr2.record_micro_batch(total_tokens=300, trained_tokens=120)
    tr2.end_step(step_elapsed_sec=3.0)
    assert tr2.total_tok_per_sec() == pytest.approx(100.0)
    assert tr2.trained_tok_per_sec() == pytest.approx(40.0)
    assert tr2.measured_steps == 2


def test_cast_peft_dtypes_keeps_embeddings_and_lm_head_fp16() -> None:
    torch = pytest.importorskip("torch")
    from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

    import train_sft_kaggle

    cfg = Qwen3Config(
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float16)
    prepared = train_sft_kaggle.prepare_kbit_model_keep_embeddings_fp16(
        model, use_gradient_checkpointing=True
    )
    assert prepared.model.embed_tokens.weight.dtype == torch.float16
    assert prepared.lm_head.weight.dtype == torch.float16
    norm_dtypes = [
        p.dtype for n, p in prepared.named_parameters() if "norm" in n.lower()
    ]
    assert norm_dtypes and all(d == torch.float32 for d in norm_dtypes)
    assert not prepared.model.embed_tokens.weight.requires_grad
    assert not prepared.lm_head.weight.requires_grad


def test_train_smoke_mlx_uses_custom_loss_and_no_mask_prompt() -> None:
    src = Path("scripts/train_smoke_mlx.py").read_text(encoding="utf-8")
    _top_imports, _all_imports, names = _code_names_and_imports(src)
    assert "mask_prompt" not in names
    assert "mlx_lm.tuner.trainer" in src or "from mlx_lm.tuner.trainer import" in src
    assert "render_chat" in names
    assert "<|im_start|>user" not in src

    import inspect
    import train_smoke_mlx

    sig = inspect.signature(train_smoke_mlx.iterate_mlx_batches)
    assert list(sig.parameters.keys()) == [
        "dataset",
        "batch_size",
        "max_seq_length",
        "loop",
        "seed",
        "comm_group",
    ]
    assert sig.parameters["loop"].default is False
    assert sig.parameters["seed"].default is None
    assert sig.parameters["comm_group"].default is None

    examples = [
        {"input_ids": [0, 10, 11, 1], "labels": [-100, -100, 11, 1], "attention_mask": [1, 1, 1, 1]},
        {"input_ids": [0, 20, 1], "labels": [-100, 20, 1], "attention_mask": [1, 1, 1]},
    ]
    batches = list(train_smoke_mlx.make_masked_mlx_batches(examples, batch_size=1, pad_token_id=2, seed=0))
    assert len(batches) == 2
    for inp, lbl in batches:
        assert inp[0][0] == 0
        assert lbl[0][0] == -100
        assert lbl[0][-1] == 1


def test_train_smoke_mlx_tiny_qwen3_3_steps_and_mask_invariant(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    optim = pytest.importorskip("mlx.optimizers")
    mq3 = pytest.importorskip("mlx_lm.models.qwen3")
    mt = pytest.importorskip("mlx_lm.tuner.trainer")

    import train_smoke_mlx

    mx.random.seed(0)
    args_cfg = mq3.ModelArgs(
        model_type="qwen3",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        vocab_size=64,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        rope_theta=10000.0,
    )
    model = mq3.Model(args_cfg)
    loss_fn = train_smoke_mlx._build_mlx_loss_fn()

    # Check loss(model, input_ids, labels) signature
    import inspect
    assert list(inspect.signature(loss_fn).parameters.keys()) == ["model", "input_ids", "labels"]

    # Mask invariance: appending tokens with labels=-100 must NOT change loss or token count
    base_inp = mx.array([[0, 5, 6, 7, 8, 1]], dtype=mx.int32)
    base_lbl = mx.array([[-100, -100, 6, 7, 8, 1]], dtype=mx.int32)
    pad_inp = mx.array([[0, 5, 6, 7, 8, 1, 2, 2, 2, 2]], dtype=mx.int32)
    pad_lbl = mx.array([[-100, -100, 6, 7, 8, 1, -100, -100, -100, -100]], dtype=mx.int32)

    l_base, n_base = loss_fn(model, base_inp, base_lbl)
    l_pad, n_pad = loss_fn(model, pad_inp, pad_lbl)
    mx.eval(l_base, n_base, l_pad, n_pad)
    assert int(n_base.item()) == 4
    assert int(n_pad.item()) == 4
    assert float(l_base.item()) == pytest.approx(float(l_pad.item()), rel=1e-5, abs=1e-5)

    # Also verify manual CE on active shifted positions matches exactly
    logits = model(base_inp[:, :-1])
    ce_manual = nn.losses.cross_entropy(logits[:, 1:, :], base_lbl[:, 2:], reduction="mean")
    mx.eval(ce_manual)
    assert float(l_base.item()) == pytest.approx(float(ce_manual.item()), rel=1e-5, abs=1e-5)

    # Run real mlx_lm.tuner.trainer.train() for 3 steps
    dataset = [
        {"id": "a", "input_ids": [0, 5, 6, 7, 8, 1], "labels": [-100, -100, 6, 7, 8, 1], "attention_mask": [1] * 6},
        {"id": "b", "input_ids": [0, 9, 10, 11, 1], "labels": [-100, -100, 10, 11, 1], "attention_mask": [1] * 5},
    ]
    reported: list[float] = []

    class _CB(mt.TrainingCallback):
        def on_train_loss_report(self, train_info: dict) -> None:
            reported.append(float(train_info["train_loss"]))

    t_args = mt.TrainingArgs(
        batch_size=1,
        iters=3,
        val_batches=0,
        steps_per_report=1,
        steps_per_eval=10,
        steps_per_save=3,
        max_seq_length=32,
        adapter_file=str(tmp_path / "adapters.safetensors"),
        grad_checkpoint=True,
    )
    mt.train(
        model=model,
        optimizer=optim.AdamW(learning_rate=1e-3),
        train_dataset=dataset,
        val_dataset=None,
        args=t_args,
        loss=loss_fn,
        iterate_batches=train_smoke_mlx.iterate_mlx_batches,
        training_callback=_CB(),
    )
    assert len(reported) == 3
    assert all(x > 0 for x in reported)


def test_package_subsets_copies_and_verifies_sha256(tmp_path: Path) -> None:
    import package_subsets

    src_dir = tmp_path / "src_v1"
    src_dir.mkdir()
    f1 = src_dir / "S1K-mid.jsonl"
    f1_bytes = b'{"id": "1"}\n'
    f1.write_bytes(f1_bytes)
    manifest = {
        "version": "v1",
        "output_sha256": {
            "S1K-mid.jsonl": hashlib.sha256(f1_bytes).hexdigest(),
        },
    }
    (src_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    tok_dir = tmp_path / "tok_plain"
    tok_dir.mkdir()
    tok_cfg_bytes = b'{"bos_token": "<|im_start|>"}\n'
    (tok_dir / "tokenizer_config.json").write_bytes(tok_cfg_bytes)
    tok_json_bytes = b'{"version": "1.0"}\n'
    (tok_dir / "tokenizer.json").write_bytes(tok_json_bytes)

    out_dir = tmp_path / "pkg_out"
    res = package_subsets.package_subsets_dir(src_dir, out_dir, tokenizer_dir=tok_dir)
    assert res["verified_files"] == 1
    assert res["tokenizer_files"] == 2
    assert (out_dir / "S1K-mid.jsonl").read_bytes() == f1_bytes
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "tokenizer" / "tokenizer_config.json").read_bytes() == tok_cfg_bytes
    assert (out_dir / "tokenizer" / "tokenizer.json").read_bytes() == tok_json_bytes
    tman = json.loads((out_dir / "tokenizer_manifest.json").read_text(encoding="utf-8"))
    assert tman["files"]["tokenizer_config.json"] == hashlib.sha256(tok_cfg_bytes).hexdigest()
    assert tman["files"]["tokenizer.json"] == hashlib.sha256(tok_json_bytes).hexdigest()

    # Missing tokenizer dir -> MUST raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        package_subsets.package_subsets_dir(src_dir, tmp_path / "pkg_notok", tokenizer_dir=tmp_path / "missing_tok")

    # Corrupted SHA -> MUST raise ValueError
    f1.write_bytes(b'{"id": "CORRUPTED"}\n')
    with pytest.raises(ValueError, match="SHA-256|mismatch"):
        package_subsets.package_subsets_dir(src_dir, tmp_path / "pkg_bad", tokenizer_dir=tok_dir)


def _strict_parse_json_line(line: str) -> dict:
    def _reject_const(val: str):
        raise ValueError(f"Non-standard JSON constant found: {val}")

    return json.loads(line, parse_constant=_reject_const)


def test_safeguard_nonfinite_grad_norm_vs_nan_loss(tmp_path: Path) -> None:
    import train_sft_kaggle
    from types import SimpleNamespace

    # Helper to run callback directly with deterministic (loss, grad_norm) sequence
    def _run_seq(events: list[tuple[float, float]], *, max_consec: int = 10, save_steps: int = 2) -> dict:
        run_dir = tmp_path / f"seq_{len(events)}_{abs(hash(tuple(events))) % 10000}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoint-2").mkdir()
        (run_dir / "checkpoint-2" / "trainer_state.json").write_text("{}", encoding="utf-8")

        cb, flags, step_losses = train_sft_kaggle.build_safeguard_callback(
            run_dir=run_dir,
            metrics_path=run_dir / "metrics.jsonl",
            t0=0.0,
            max_seconds=3600.0,
            stop_after_step=None,
            max_consecutive_nonfinite_grad=max_consec,
        )
        for step, (loss_v, gn_v) in enumerate(events, start=1):
            state = SimpleNamespace(global_step=step)
            control = SimpleNamespace(
                should_save=(step % save_steps == 0),
                should_evaluate=False,
                should_training_stop=False,
            )
            cb.on_log(None, state, control, logs={"loss": loss_v, "grad_norm": gn_v})
            if control.should_training_stop:
                break
        # Verify metrics.jsonl is strictly valid JSON (no NaN / Infinity tokens)
        raw_lines = [ln for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        parsed = [_strict_parse_json_line(ln) for ln in raw_lines]
        return {"flags": flags, "control": control, "parsed": parsed, "step_losses": step_losses, "steps_run": step}

    # Case 1: first 3 steps inf grad_norm + finite loss -> completes, skipped_steps=3
    r1 = _run_seq(
        [(1.5, float("inf")), (1.4, float("inf")), (1.3, float("inf")), (1.2, 0.8), (1.1, 0.7)],
        max_consec=10,
    )
    assert r1["flags"]["status"] == "completed"
    assert r1["flags"]["nan_detected"] is False
    assert r1["flags"]["skipped_steps"] == 3
    assert r1["flags"]["consecutive_nonfinite_grad"] == 0
    assert r1["parsed"][0]["grad_norm"] is None
    assert r1["parsed"][3]["grad_norm"] == pytest.approx(0.8)

    # Case 2: 10 consecutive inf grad_norm -> stops with failed_nan at step 10, no save
    r2 = _run_seq([(1.0, float("inf"))] * 12, max_consec=10, save_steps=5)
    assert r2["steps_run"] == 10
    assert r2["flags"]["status"] == "failed_nan"
    assert r2["flags"]["nan_detected"] is True
    assert r2["flags"]["skipped_steps"] == 10
    assert r2["control"].should_save is False
    assert r2["control"].should_training_stop is True

    # Case 3: finite grad_norm resets consecutive counter (9 inf, 1 finite, 9 inf -> completes)
    r3 = _run_seq([(1.0, float("inf"))] * 9 + [(0.9, 0.5)] + [(0.8, float("inf"))] * 9, max_consec=10)
    assert r3["flags"]["status"] == "completed"
    assert r3["flags"]["skipped_steps"] == 18

    # Case 4: NaN loss stops immediately on step 1, no checkpoint saved
    r4 = _run_seq([(float("nan"), 0.5), (0.9, 0.5)], max_consec=10, save_steps=1)
    assert r4["steps_run"] == 1
    assert r4["flags"]["status"] == "failed_nan"
    assert r4["flags"]["nan_detected"] is True
    assert r4["control"].should_save is False
    assert r4["parsed"][0]["loss"] is None


def test_chunked_masked_lm_loss_mixed_fp32_hidden_fp16_lm_head() -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    import train_sft_kaggle

    torch.manual_seed(0)
    bsz, seq, hidden, vocab = 2, 32, 32, 128
    h_f32_ref = torch.randn(bsz, seq, hidden, dtype=torch.float32, requires_grad=True)
    h_f32_mix = h_f32_ref.detach().clone().requires_grad_(True)

    lm_f32 = torch.nn.Linear(hidden, vocab, bias=False, dtype=torch.float32)
    lm_f16 = torch.nn.Linear(hidden, vocab, bias=False, dtype=torch.float16)
    lm_f16.weight.data.copy_(lm_f32.weight.data.to(torch.float16))

    labels = torch.randint(0, vocab, (bsz, seq))
    labels[:, :8] = -100

    # Float32 reference
    ref_logits = lm_f32(h_f32_ref[:, :-1, :])
    ref_loss = F.cross_entropy(ref_logits.reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100)

    # Mixed precision: float32 hidden + float16 lm_head
    mix_loss = train_sft_kaggle.chunked_masked_lm_loss(h_f32_mix, lm_f16, labels, chunk_size=12)
    mix_loss.backward()

    assert mix_loss.dtype == torch.float32
    assert mix_loss.item() == pytest.approx(ref_loss.item(), rel=0.01)
    assert h_f32_mix.grad is not None
    assert h_f32_mix.grad.dtype == torch.float32
    assert torch.isfinite(h_f32_mix.grad).all()


def test_smoke_orchestrator_runs_two_subprocesses_and_propagates_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import train_sft_kaggle

    subsets_dir = tmp_path / "subsets"
    subsets_dir.mkdir()
    (subsets_dir / "manifest.json").write_text("{}", encoding="utf-8")
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    out_dir = tmp_path / "runs"
    report_path = tmp_path / "kaggle_smoke.md"
    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "engine": "unsloth",
        "max_hours": 8.0,
        "subsets_dir": str(subsets_dir),
        "tokenizer_dir": str(tok_dir),
        "outputs_dir": str(out_dir),
        "train": {"max_len": 4096},
        "smoke": {
            "longest_n": 16,
            "max_steps": 10,
            "gradient_accumulation_steps": 2,
            "interrupt_at_step": 5,
            "report_path": str(report_path),
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Happy path: 2 subprocesses in order, peak memory = max(stage1, stage2), skipped_steps reported
    calls: list[list[str]] = []

    def _fake_run_ok(cmd, **kwargs):
        calls.append(list(cmd))
        rid_idx = cmd.index("--run-id") + 1
        rdir = out_dir / cmd[rid_idx]
        rdir.mkdir(parents=True, exist_ok=True)
        stage = cmd[cmd.index("--smoke-stage") + 1]
        if stage == "first":
            meta = {
                "run_id": cmd[rid_idx],
                "engine": "unsloth",
                "git_hash": "abc123",
                "status": "interrupted_smoke",
                "peak_train_gpu_gb": 11.4,
                "peak_eval_gpu_gb": 0.0,
                "peak_gpu_gb": 11.4,
                "skipped_steps": 2,
                "total_tok_per_sec": 500.0,
                "trained_tok_per_sec": 300.0,
                "trainable_params": 100,
                "total_params": 1000,
                "step_losses": [{"step": 1, "loss": 2.0}],
            }
        else:
            meta = {
                "run_id": cmd[rid_idx],
                "engine": "unsloth",
                "git_hash": "abc123",
                "status": "completed",
                "peak_train_gpu_gb": 9.8,
                "peak_eval_gpu_gb": 12.1,
                "peak_gpu_gb": 12.1,
                "skipped_steps": 3,
                "total_tok_per_sec": 800.0,
                "trained_tok_per_sec": 450.0,
                "trainable_params": 100,
                "total_params": 1000,
                "step_losses": [{"step": 6, "loss": 1.5}],
                "subset_tokens": {"S1K-mid": 2_000_000},
            }
        (rdir / "run.json").write_text(json.dumps(meta), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_run_ok)
    res = train_sft_kaggle.run_smoke_subprocesses(
        config_path=cfg_path,
        cfg=cfg,
        engine="unsloth",
        subset="S1K-mid",
        subsets_dir=subsets_dir,
        tokenizer_dir=tok_dir,
        run_id="smoke_test_run",
        max_hours=8.0,
    )
    assert len(calls) == 2
    assert calls[0][calls[0].index("--smoke-stage") + 1] == "first"
    assert calls[1][calls[1].index("--smoke-stage") + 1] == "resume"
    for c in calls:
        assert "--config" in c and str(cfg_path) in c
        assert "--engine" in c and "unsloth" in c
        assert "--subset" in c and "S1K-mid" in c
        assert "--subsets-dir" in c and str(subsets_dir) in c
        assert "--tokenizer-dir" in c and str(tok_dir) in c
        assert "--run-id" in c and "smoke_test_run" in c
        assert "--max-hours" in c
    assert res["peak_train_gpu_gb"] == pytest.approx(11.4)
    assert res["peak_eval_gpu_gb"] == pytest.approx(12.1)
    assert res["peak_gpu_gb"] == pytest.approx(12.1)
    assert res["skipped_steps"] == 3
    rep_txt = report_path.read_text(encoding="utf-8")
    assert "11.4" in rep_txt and "12.1" in rep_txt
    assert "skipped_steps" in rep_txt or "Atlanan adım" in rep_txt
    assert "3" in rep_txt

    # Stage 1 fails -> MUST exit with rc=2 and NOT launch stage 2
    calls_fail1: list[list[str]] = []

    def _fake_fail1(cmd, **kwargs):
        calls_fail1.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 2)

    monkeypatch.setattr(subprocess, "run", _fake_fail1)
    with pytest.raises(SystemExit) as exc1:
        train_sft_kaggle.run_smoke_subprocesses(
            config_path=cfg_path,
            cfg=cfg,
            engine="unsloth",
            subset="S1K-mid",
            subsets_dir=subsets_dir,
            tokenizer_dir=tok_dir,
            run_id="smoke_fail1",
            max_hours=8.0,
        )
    assert exc1.value.code == 2
    assert len(calls_fail1) == 1

    # Stage 2 fails -> MUST exit with rc=3
    calls_fail2: list[list[str]] = []

    def _fake_fail2(cmd, **kwargs):
        calls_fail2.append(list(cmd))
        stage = cmd[cmd.index("--smoke-stage") + 1]
        if stage == "first":
            rid_idx = cmd.index("--run-id") + 1
            rdir = out_dir / cmd[rid_idx]
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "run.json").write_text(json.dumps({"peak_train_gpu_gb": 10.0, "peak_eval_gpu_gb": 0.0, "skipped_steps": 0}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)
        return subprocess.CompletedProcess(cmd, 3)

    monkeypatch.setattr(subprocess, "run", _fake_fail2)
    with pytest.raises(SystemExit) as exc2:
        train_sft_kaggle.run_smoke_subprocesses(
            config_path=cfg_path,
            cfg=cfg,
            engine="unsloth",
            subset="S1K-mid",
            subsets_dir=subsets_dir,
            tokenizer_dir=tok_dir,
            run_id="smoke_fail2",
            max_hours=8.0,
        )
    assert exc2.value.code == 3
    assert len(calls_fail2) == 2
