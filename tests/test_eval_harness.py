"""TDD tests for Faz 1 evaluation harness (prompts, metrics, backends, runner, report)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from bilgecot.eval.backends import (
    GenerationResult,
    MLXBackend,
    MockBackend,
    VLLMBackend,
    encode_prompt_ids,
    truncate_on_stop,
)
from bilgecot.eval.datasets import read_jsonl
from bilgecot.eval.metrics import (
    compute_eval_metrics,
    extract_think_segment,
    is_looping_generation,
    unbiased_pass_at_k,
)
from bilgecot.eval.prompts import (
    BASE_FEWSHOT_EXAMPLES,
    MATH_FEWSHOT_EXAMPLES,
    build_prompt,
    default_stop_sequences,
    prompt_metadata,
)
from bilgecot.eval.run_eval import load_eval_config, run_evaluation
from bilgecot.report import render_baseline_markdown


def test_fewshot_examples_are_five_original_turkish_problems() -> None:
    assert len(BASE_FEWSHOT_EXAMPLES) == 5
    for ex in BASE_FEWSHOT_EXAMPLES:
        assert "question" in ex and "solution" in ex and "answer" in ex
        assert len(ex["question"]) > 20


def test_build_prompt_base_fewshot_and_chat_think() -> None:
    p_base = build_prompt("Bir sepette 5 elma var, 3 daha eklendi. Kaç elma?", mode="base_fewshot")
    assert p_base.count("Soru:") == 6  # 5 shots + 1 target
    assert p_base.rstrip().endswith("Çözüm:")

    p_think = build_prompt("2 + 2 kaçtır?", mode="chat_think")
    assert "<|im_start|>user\n2 + 2 kaçtır?<|im_end|>" in p_think
    assert p_think.endswith("<|im_start|>assistant\n<think>\n")

    p_direct = build_prompt("12 + 8 kaçtır?", mode="direct_answer")
    assert p_direct.startswith("Soruları çözüm yazmadan yalnızca cevapla.")
    assert p_direct.count("Soru:") == 6  # 5 shots + 1 target
    assert p_direct.count("Cevap:") == 6
    assert "Çözüm" not in p_direct
    assert p_direct.endswith("Soru: 12 + 8 kaçtır?\nCevap:")
    assert default_stop_sequences("direct_answer") == ["\n"]
    assert prompt_metadata("direct_answer")["num_shots"] == 5

    # Ensure build_direct_answer_prompt is defined exactly once in prompts.py
    prompts_src = Path("src/bilgecot/eval/prompts.py").read_text(encoding="utf-8")
    assert prompts_src.count("def build_direct_answer_prompt(") == 1


def test_truncate_on_stop_sequence() -> None:
    text = "Adım 1: 4 + 5 = 9.\nCevap: 9\n\nSoru: Yeni sahte soru?"
    trimmed, hit = truncate_on_stop(text, ["\nSoru:", "\n\nSoru:"])
    assert hit is True
    assert trimmed == "Adım 1: 4 + 5 = 9.\nCevap: 9"


def test_unbiased_pass_at_k_known_values() -> None:
    assert unbiased_pass_at_k(4, 0, 1) == pytest.approx(0.0)
    assert unbiased_pass_at_k(4, 4, 1) == pytest.approx(1.0)
    assert unbiased_pass_at_k(4, 2, 1) == pytest.approx(0.5)
    # n=4, c=1, k=2 -> 1 - C(3,2)/C(4,2) = 1 - 3/6 = 0.5
    assert unbiased_pass_at_k(4, 1, 2) == pytest.approx(0.5)
    # n=4, c=2, k=3 -> 1 - 0 = 1.0
    assert unbiased_pass_at_k(4, 2, 3) == pytest.approx(1.0)


def test_extract_think_segment_handles_closed_and_unclosed() -> None:
    think, unclosed = extract_think_segment("<think>\nAdım 1: 2+2=4.\n</think>\n\nCevap: 4")
    assert "Adım 1" in think
    assert unclosed is False

    think2, unclosed2 = extract_think_segment("<think>\nSonsuz düşünce...")
    assert "Sonsuz" in think2
    assert unclosed2 is True

    think3, unclosed3 = extract_think_segment("Doğrudan çözüm. Cevap: 4")
    assert think3 == ""
    assert unclosed3 is False


def test_compute_eval_metrics_aggregates_acc_passk_and_format_errors() -> None:
    records = [
        {
            "id": "q1",
            "gold": "29",
            "answer_type": "int",
            "category": "ulestirme",
            "steps": 3,
            "samples": [
                {
                    "text": "<think>\nAyşe dört arkadaşına üçer kalem verdi, toplam 29 olur.\n</think>\n\nCevap: 29",
                    "pred": "29",
                    "correct": True,
                    "num_tokens": 30,
                    "finish_reason": "stop",
                },
                {
                    "text": "<think>\nYanlış hesap yaptım.\n</think>\n\nCevap: 28",
                    "pred": "28",
                    "correct": False,
                    "num_tokens": 20,
                    "finish_reason": "stop",
                },
            ],
        },
        {
            "id": "q2",
            "gold": "12",
            "answer_type": "int",
            "category": "kesir",
            "steps": 3,
            "samples": [
                {
                    "text": "<think>\nKapanmayan düşünce metni...",
                    "pred": None,
                    "correct": False,
                    "num_tokens": 512,
                    "finish_reason": "length",
                },
                {
                    "text": "<think>\nKumaşın tamamı 12 metre olur.\n</think>\n\nCevap: 12",
                    "pred": "12",
                    "correct": True,
                    "num_tokens": 25,
                    "finish_reason": "stop",
                },
            ],
        },
    ]
    metrics = compute_eval_metrics(records, k_values=(1, 2), compute_tr_ratio=True)
    assert metrics["num_questions"] == 2
    assert metrics["acc"] == pytest.approx(0.5)  # first sample: q1 True, q2 False
    assert metrics["pass@1"] == pytest.approx(0.5)  # both questions have 1/2
    assert metrics["pass@2"] == pytest.approx(1.0)
    assert metrics["unclosed_think_rate"] == pytest.approx(0.25)  # 1 of 4 samples
    assert metrics["unextractable_rate"] == pytest.approx(0.25)
    assert metrics["truncated_rate"] == pytest.approx(0.25)
    assert metrics["mean_tr_ratio"] >= 0.85
    assert "ulestirme" in metrics["by_category"]


def test_run_evaluation_enforces_repetition_penalty_guard(tmp_path: Path) -> None:
    eval_file = tmp_path / "mini.jsonl"
    eval_file.write_text(
        json.dumps({"id": "q1", "question": "2+2?", "gold": "4", "answer_type": "int"}) + "\n",
        encoding="utf-8",
    )
    bad_cfg = {
        "run_id": "bad_rp",
        "dataset_path": str(eval_file),
        "dataset_name": "mini",
        "model_name": "mock",
        "backend": "mock",
        "prompt_mode": "base_fewshot",
        "max_new_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": 1.1,  # NOT allowed without allow_non_unit_rp=True
        "seed": 0,
        "num_samples": 1,
        "output_root": str(tmp_path / "outputs"),
    }
    with pytest.raises(ValueError, match="repetition_penalty"):
        run_evaluation(bad_cfg, backend_override=MockBackend(["Cevap: 4"]))


def test_run_evaluation_end_to_end_and_resume(tmp_path: Path) -> None:
    eval_file = tmp_path / "mini.jsonl"
    rows = [
        {"id": "q1", "question": "2+2?", "gold": "4", "answer_type": "int"},
        {"id": "q2", "question": "3+5?", "gold": "8", "answer_type": "int"},
    ]
    eval_file.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    cfg = {
        "run_id": "test_run",
        "dataset_path": str(eval_file),
        "dataset_name": "mini",
        "model_name": "Bilge-9B-base (mock)",
        "backend": "mock",
        "prompt_mode": "base_fewshot",
        "max_new_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "seed": 0,
        "num_samples": 1,
        "output_root": str(tmp_path / "outputs"),
    }
    backend = MockBackend(["Adım 1: 2+2=4.\nCevap: 4", "Adım 1: 3+5=9.\nCevap: 9"])
    summary = run_evaluation(cfg, backend_override=backend)
    assert summary["metrics"]["acc"] == pytest.approx(0.5)
    run_dir = tmp_path / "outputs" / "test_run"
    assert (run_dir / "meta.json").is_file()
    assert (run_dir / "generations.jsonl").is_file()
    assert (run_dir / "summary.json").is_file()

    # Resuming an already completed run should invoke backend 0 additional times
    backend_empty = MockBackend([])
    summary2 = run_evaluation(cfg, backend_override=backend_empty, resume=True)
    assert summary2["metrics"]["acc"] == pytest.approx(0.5)


def test_render_baseline_markdown_formats_tables() -> None:
    summaries = [
        {
            "run_id": "bilge9b_base_sub200_rp10",
            "model_name": "Bilge-9B-base (5-shot)",
            "backend": "mlx",
            "dataset_name": "gsm8k_tr_sub200",
            "repetition_penalty": 1.0,
            "seed": 0,
            "git_hash": "e905572",
            "metrics": {
                "num_questions": 200,
                "acc": 0.52,
                "pass@1": 0.52,
                "mean_response_tokens": 120.0,
                "mean_tr_ratio": 0.98,
                "unextractable_rate": 0.01,
                "truncated_rate": 0.02,
            },
        },
        {
            "run_id": "bilge9b_base_sub50_rp11",
            "model_name": "Bilge-9B-base (5-shot)",
            "backend": "mlx",
            "dataset_name": "gsm8k_tr_sub200_rp11_reg50",
            "repetition_penalty": 1.1,
            "seed": 0,
            "git_hash": "e905572",
            "metrics": {
                "num_questions": 50,
                "acc": 0.14,
                "pass@1": 0.14,
                "mean_response_tokens": 180.0,
                "mean_tr_ratio": 0.95,
                "unextractable_rate": 0.10,
                "truncated_rate": 0.12,
            },
        },
    ]
    md = render_baseline_markdown(summaries)
    assert "# Baseline Değerlendirme Raporu" in md
    assert "52.0%" in md
    assert "14.0%" in md
    assert "KTS-Bilge-9B-Reasoning" in md
    assert "Qwen3-8B" in md


class _FakeTokenizer:
    """Minimal deterministic tokenizer matching Bilge's bos_token_id=0 contract."""

    def __init__(self, bos_token_id: int = 0) -> None:
        self.bos_token_id = bos_token_id

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [10 + (ord(ch) % 90) for ch in text]
        if add_special_tokens:
            return [self.bos_token_id] + ids
        return ids


def _install_fake_vllm(monkeypatch: pytest.MonkeyPatch, fake_tok: object) -> dict:
    """Install a lightweight fake `vllm` module to test VLLMBackend without GPU."""
    recorder: dict = {"init_kwargs": None, "generate_calls": []}

    class _FakeSamplingParams:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class _FakeCompletion:
        def __init__(self, text: str, token_ids: list[int], finish_reason: str = "stop") -> None:
            self.text = text
            self.token_ids = token_ids
            self.finish_reason = finish_reason

    class _FakeRequestOutput:
        def __init__(self, outputs: list[_FakeCompletion]) -> None:
            self.outputs = outputs

    class _FakeLLM:
        def __init__(self, **kwargs: object) -> None:
            recorder["init_kwargs"] = kwargs

        def get_tokenizer(self) -> object:
            return fake_tok

        def generate(
            self,
            prompts: list,
            sampling_params: _FakeSamplingParams,
            use_tqdm: bool = False,
            lora_request: object = None,
        ) -> list[_FakeRequestOutput]:
            recorder["generate_calls"].append(
                {
                    "prompts": prompts,
                    "sampling_params": sampling_params.kwargs,
                    "use_tqdm": use_tqdm,
                    "lora_request": lora_request,
                }
            )
            n = int(sampling_params.kwargs.get("n", 1))
            out = []
            for idx, _ in enumerate(prompts):
                comps = [
                    _FakeCompletion(
                        text=f"Adım 1.\nCevap: {idx + 1}",
                        token_ids=[1, 2, 3, 4],
                        finish_reason="stop",
                    )
                    for _ in range(n)
                ]
                out.append(_FakeRequestOutput(comps))
            return out

    fake_mod = types.ModuleType("vllm")
    fake_mod.LLM = _FakeLLM  # type: ignore[attr-defined]
    fake_mod.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_mod)

    class _FakeLoRARequest:
        def __init__(self, lora_name: str, lora_int_id: int, lora_path: str) -> None:
            self.lora_name = lora_name
            self.lora_int_id = lora_int_id
            self.lora_path = lora_path

    fake_lora_pkg = types.ModuleType("vllm.lora")
    fake_lora_req = types.ModuleType("vllm.lora.request")
    fake_lora_req.LoRARequest = _FakeLoRARequest  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.lora", fake_lora_pkg)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_lora_req)
    return recorder


def test_vllm_backend_lora_support_and_default_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tok = _FakeTokenizer(bos_token_id=0)
    recorder = _install_fake_vllm(monkeypatch, fake_tok)

    # Without lora_path: enable_lora NOT set, lora_request is None
    b_base = VLLMBackend("BILGEM-AI/Bilge-9B-base", dtype="half")
    assert "enable_lora" not in recorder["init_kwargs"]
    b_base.generate_batch(
        ["Soru: 1+1?"],
        max_new_tokens=16,
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.0,
        stop_sequences=[],
        seed=0,
        add_bos=True,
    )
    assert recorder["generate_calls"][-1]["lora_request"] is None

    # With lora_path: enable_lora=True, max_lora_rank=32, LoRARequest passed
    b_lora = VLLMBackend("BILGEM-AI/Bilge-9B-base", dtype="half", lora_path="/tmp/my_adapter")
    assert recorder["init_kwargs"]["enable_lora"] is True
    assert recorder["init_kwargs"]["max_lora_rank"] == 32
    b_lora.generate_batch(
        ["Soru: 1+1?"],
        max_new_tokens=16,
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.0,
        stop_sequences=[],
        seed=0,
        add_bos=True,
    )
    req = recorder["generate_calls"][-1]["lora_request"]
    assert req is not None
    assert req.lora_path == "/tmp/my_adapter"


def test_vllm_backend_sets_generation_config_vllm_and_batches_token_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tok = _FakeTokenizer(bos_token_id=0)
    recorder = _install_fake_vllm(monkeypatch, fake_tok)

    backend = VLLMBackend(
        "BILGEM-AI/Bilge-9B-base",
        tensor_parallel_size=2,
        dtype="half",
    )
    assert recorder["init_kwargs"]["generation_config"] == "vllm"
    assert recorder["init_kwargs"]["tensor_parallel_size"] == 2
    assert recorder["init_kwargs"]["dtype"] == "half"
    assert backend.supports_batch is True

    prompts = ["Soru: 2+2?\nÇözüm:", "Soru: 3+5?\nÇözüm:"]
    batched = backend.generate_batch(
        prompts,
        max_new_tokens=64,
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.0,
        stop_sequences=["\nSoru:"],
        seed=0,
        add_bos=True,
        num_samples=1,
    )
    assert len(recorder["generate_calls"]) == 1
    sent_prompts = recorder["generate_calls"][0]["prompts"]
    assert len(sent_prompts) == 2
    for sent, raw_p in zip(sent_prompts, prompts, strict=True):
        assert "prompt_token_ids" in sent
        assert sent["prompt_token_ids"] == encode_prompt_ids(fake_tok, raw_p, add_bos=True)
        assert sent["prompt_token_ids"][0] == 0
    assert len(batched) == 2
    assert batched[0][0].text == "Adım 1.\nCevap: 1"


def test_mlx_and_vllm_prompt_token_ids_match_exactly_on_20_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Use the real local Bilge tokenizer (CPU-only, no model weights loaded) if available;
    # fall back to _FakeTokenizer otherwise.
    tok_dir = Path("models/bilge-9b-4bit-head8")
    if (tok_dir / "tokenizer.json").is_file():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
    else:
        tokenizer = _FakeTokenizer(bos_token_id=0)

    sub200 = Path("data/eval/gsm8k_tr_sub200.jsonl")
    if sub200.is_file():
        questions = [row["question"] for row in read_jsonl(sub200)[:20]]
    else:
        questions = [f"Örnek matematik sorusu {i}: {i} + {i+1} kaçtır?" for i in range(20)]
    assert len(questions) == 20

    # Construct MLXBackend without loading weights, and VLLMBackend with fake vLLM
    mlx_backend = MLXBackend.__new__(MLXBackend)
    mlx_backend.tokenizer = tokenizer

    recorder = _install_fake_vllm(monkeypatch, tokenizer)
    vllm_backend = VLLMBackend("BILGEM-AI/Bilge-9B-base")

    prompts = [build_prompt(q, mode="base_fewshot") for q in questions]
    vllm_backend.generate_batch(
        prompts,
        max_new_tokens=64,
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.0,
        stop_sequences=["\nSoru:"],
        seed=0,
        add_bos=True,
    )
    vllm_sent = [item["prompt_token_ids"] for item in recorder["generate_calls"][0]["prompts"]]
    mlx_ids = [mlx_backend._encode_prompt(p, add_bos=True) for p in prompts]

    assert len(vllm_sent) == 20
    assert vllm_sent == mlx_ids
    bos_id = getattr(tokenizer, "bos_token_id", None)
    assert bos_id == 0
    for ids in vllm_sent:
        assert ids[0] == 0
        # Ensure BOS is never double-prepended
        assert ids[1] != 0

    # Also verify add_bos=False matches between both backends
    vllm_no_bos = [vllm_backend._encode_prompt(p, add_bos=False) for p in prompts]
    mlx_no_bos = [mlx_backend._encode_prompt(p, add_bos=False) for p in prompts]
    assert vllm_no_bos == mlx_no_bos
    for ids in vllm_no_bos:
        assert ids[0] != 0


def test_run_evaluation_uses_single_batch_call_and_skips_completed_on_resume(
    tmp_path: Path,
) -> None:
    eval_file = tmp_path / "mini3.jsonl"
    rows = [
        {"id": "q1", "question": "1+1?", "gold": "2", "answer_type": "int"},
        {"id": "q2", "question": "2+2?", "gold": "4", "answer_type": "int"},
        {"id": "q3", "question": "3+3?", "gold": "6", "answer_type": "int"},
    ]
    eval_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = {
        "run_id": "batch_resume_test",
        "dataset_path": str(eval_file),
        "dataset_name": "mini3",
        "model_name": "Bilge-9B-base (mock-batch)",
        "backend": "mock",
        "prompt_mode": "base_fewshot",
        "max_new_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "seed": 0,
        "num_samples": 1,
        "output_root": str(tmp_path / "outputs"),
    }

    # Pre-seed q1 as already finished in generations.jsonl
    run_dir = tmp_path / "outputs" / "batch_resume_test"
    run_dir.mkdir(parents=True, exist_ok=True)
    pre_done = {
        "id": "q1",
        "question": "1+1?",
        "gold": "2",
        "answer_type": "int",
        "category": None,
        "steps": None,
        "samples": [
            {
                "sample_idx": 0,
                "text": "Cevap: 2",
                "pred": "2",
                "correct": True,
                "num_tokens": 2,
                "finish_reason": "stop",
                "generation_tps": None,
            }
        ],
    }
    (run_dir / "generations.jsonl").write_text(json.dumps(pre_done) + "\n", encoding="utf-8")

    backend = MockBackend(["Cevap: 4", "Cevap: 6"], supports_batch=True)
    summary = run_evaluation(cfg, backend_override=backend, resume=True)

    assert backend.batch_calls == 1
    assert backend.last_batch_size == 2  # q1 was skipped, q2 & q3 sent in ONE batch
    assert summary["metrics"]["num_questions"] == 3
    assert summary["metrics"]["acc"] == pytest.approx(1.0)
    saved = read_jsonl(run_dir / "generations.jsonl")
    assert [r["id"] for r in saved] == ["q1", "q2", "q3"]


def test_run_evaluation_chunked_batch_interruption_and_resume(tmp_path: Path) -> None:
    eval_file = tmp_path / "mini5.jsonl"
    rows = [
        {"id": f"q{i}", "question": f"{i}+{i}?", "gold": str(2 * i), "answer_type": "int"}
        for i in range(1, 6)
    ]
    eval_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = {
        "run_id": "chunk_crash_resume",
        "dataset_path": str(eval_file),
        "dataset_name": "mini5",
        "model_name": "Bilge-9B-base (mock-chunk)",
        "backend": "mock",
        "prompt_mode": "base_fewshot",
        "max_new_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "chunk_size": 2,
        "seed": 0,
        "num_samples": 1,
        "output_root": str(tmp_path / "outputs"),
    }

    class _CrashingBatchBackend(MockBackend):
        def generate_batch(self, prompts, **kwargs):  # type: ignore[override]
            if self.batch_calls >= 1:
                raise RuntimeError("Simulated crash on chunk 2")
            return super().generate_batch(prompts, **kwargs)

    crashing = _CrashingBatchBackend(["Cevap: 2", "Cevap: 4"], supports_batch=True)
    with pytest.raises(RuntimeError, match="Simulated crash"):
        run_evaluation(cfg, backend_override=crashing, resume=True)

    # Chunk 1 (q1, q2) must already be persisted on disk
    gen_file = tmp_path / "outputs" / "chunk_crash_resume" / "generations.jsonl"
    partial = read_jsonl(gen_file)
    assert [r["id"] for r in partial] == ["q1", "q2"]

    # Resume with healthy backend: only q3, q4, q5 run in chunks [2, 1]
    recovered = MockBackend(["Cevap: 6", "Cevap: 8", "Cevap: 10"], supports_batch=True)
    summary = run_evaluation(cfg, backend_override=recovered, resume=True)

    assert recovered.batch_calls == 2
    assert recovered.batch_sizes == [2, 1]
    assert summary["metrics"]["num_questions"] == 5
    assert summary["metrics"]["acc"] == pytest.approx(1.0)
    final_rows = read_jsonl(gen_file)
    assert [r["id"] for r in final_rows] == ["q1", "q2", "q3", "q4", "q5"]


def test_math500_fewshot_prompt_and_configs() -> None:
    assert len(MATH_FEWSHOT_EXAMPLES) == 4
    # At least one fraction and one symbolic/radical expression in examples
    answers = [ex["answer"] for ex in MATH_FEWSHOT_EXAMPLES]
    assert any("\\frac" in a or "/" in a for a in answers)
    assert any("\\sqrt" in a or "\\pi" in a or "x" in a for a in answers)

    prompt = build_prompt("x^2 - 9 = 0 denkleminin pozitif kökü kaçtır?", mode="math_fewshot")
    assert prompt.count("Soru:") == 5  # 4 shots + 1 target
    assert prompt.rstrip().endswith("Çözüm:")
    assert "Cevap:" in prompt

    for cfg_path in (
        Path("configs/eval/math500_tr_vllm.yaml"),
        Path("configs/eval/math500_tr_kaggle_2xt4.yaml"),
    ):
        cfg = load_eval_config(cfg_path)
        assert cfg["prompt_mode"] == "math_fewshot"
        assert cfg["answer_type"] == "expr"
        assert int(cfg["chunk_size"]) == 128


def test_run_evaluation_resume_recovers_from_truncated_last_line(tmp_path: Path) -> None:
    eval_file = tmp_path / "mini3.jsonl"
    rows = [
        {"id": "q1", "question": "1+1?", "gold": "2", "answer_type": "int"},
        {"id": "q2", "question": "2+2?", "gold": "4", "answer_type": "int"},
        {"id": "q3", "question": "3+3?", "gold": "6", "answer_type": "int"},
    ]
    eval_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = {
        "run_id": "trunc_resume",
        "dataset_path": str(eval_file),
        "dataset_name": "mini3",
        "model_name": "mock",
        "backend": "mock",
        "prompt_mode": "base_fewshot",
        "max_new_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "chunk_size": 2,
        "seed": 0,
        "num_samples": 1,
        "output_root": str(tmp_path / "outputs"),
    }

    run_dir = tmp_path / "outputs" / "trunc_resume"
    run_dir.mkdir(parents=True, exist_ok=True)
    valid_q1 = {
        "id": "q1",
        "question": "1+1?",
        "gold": "2",
        "answer_type": "int",
        "category": None,
        "steps": None,
        "samples": [
            {
                "sample_idx": 0,
                "text": "Cevap: 2",
                "pred": "2",
                "correct": True,
                "num_tokens": 2,
                "finish_reason": "stop",
                "generation_tps": None,
            }
        ],
    }
    # Simulate crash halfway through writing q2
    (run_dir / "generations.jsonl").write_text(
        json.dumps(valid_q1) + "\n" + '{"id": "q2", "samples": [{"text": "Ceva',
        encoding="utf-8",
    )

    backend = MockBackend(["Cevap: 4", "Cevap: 6"], supports_batch=True)
    with pytest.warns(UserWarning, match="truncated"):
        summary = run_evaluation(cfg, backend_override=backend, resume=True)

    assert backend.batch_calls == 1
    assert backend.last_batch_size == 2  # re-runs q2 + q3 cleanly
    assert summary["metrics"]["num_questions"] == 3
    assert summary["metrics"]["acc"] == pytest.approx(1.0)
    # File must now parse cleanly with zero warnings
    reloaded = read_jsonl(run_dir / "generations.jsonl")
    assert [r["id"] for r in reloaded] == ["q1", "q2", "q3"]


def test_chat_think_model_template_uses_apply_chat_template_and_suffix(tmp_path: Path) -> None:
    calls: list[dict] = []

    class _ChatTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            calls.append(
                {
                    "messages": messages,
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                    "enable_thinking": enable_thinking,
                }
            )
            user_msg = messages[-1]["content"]
            eff = "#reasoning_effort=medium" if enable_thinking else ""
            return (
                f"<|im_start|>system\n{eff}<|im_end|>\n"
                f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n"
            )

    tok = _ChatTokenizer()
    rendered = build_prompt(
        "Bir kutuda 12 kalem var.",
        mode="chat_think",
        enable_thinking=True,
        chat_template="model",
        tokenizer=tok,
    )
    assert len(calls) == 1
    assert calls[0]["tokenize"] is False
    assert calls[0]["add_generation_prompt"] is True
    assert calls[0]["enable_thinking"] is True
    assert "Son satıra yalnızca 'Cevap: ' yaz ve ardından sonucu ekle." in calls[0]["messages"][-1]["content"]
    assert "<cevap>" not in calls[0]["messages"][-1]["content"]
    assert "<cevap>" not in rendered
    assert "#reasoning_effort=medium" in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think>\n")

    # End-to-end via run_evaluation with chat_template="model"
    eval_file = tmp_path / "kts_mini.jsonl"
    eval_file.write_text(
        json.dumps({"id": "k1", "question": "3 + 4 kaçtır?", "gold": "7", "answer_type": "int"})
        + "\n",
        encoding="utf-8",
    )
    backend = MockBackend(["3+4=7 olur.\n</think>\n\nCevap: 7"], supports_batch=True)
    backend.tokenizer = tok
    cfg = {
        "run_id": "kts_template_test",
        "dataset_path": str(eval_file),
        "dataset_name": "kts_mini",
        "model_name": "KTS-Bilge-9B-Reasoning",
        "backend": "mock",
        "prompt_mode": "chat_think",
        "chat_template": "model",
        "enable_thinking": True,
        "add_bos": False,
        "max_new_tokens": 4096,
        "temperature": 0.6,
        "top_p": 0.95,
        "repetition_penalty": 1.0,
        "seed": 0,
        "num_samples": 1,
        "output_root": str(tmp_path / "outputs"),
    }
    summary = run_evaluation(cfg, backend_override=backend)
    assert summary["metrics"]["acc"] == pytest.approx(1.0)
    assert len(calls) == 2

    # Verify both KTS YAML configs enable chat_template="model"
    for p in (
        Path("configs/eval/kts_bilge_9b_reasoning_gsm8k_kaggle_2xt4.yaml"),
        Path("configs/eval/kts_bilge_9b_reasoning_math500_kaggle_2xt4.yaml"),
    ):
        kts_cfg = load_eval_config(p)
        assert kts_cfg["prompt_mode"] == "chat_think"
        assert kts_cfg["chat_template"] == "model"
        assert int(kts_cfg["max_new_tokens"]) == 4096


def test_is_looping_generation_and_loop_rate_metric() -> None:
    chunk = "Tekrar eden bir cümle dizisi ve kontrol adımı burada sürekli döner. "  # >60 chars
    assert len(chunk) >= 60
    looping_text = "Başlangıç adımı.\n" + chunk * 6
    normal_long_text = "".join(f"Farklı adım {i}: sonuç {i * 7 + 3} elde edilir.\n" for i in range(40))

    assert is_looping_generation(looping_text, "length") is True
    assert is_looping_generation(looping_text, "stop") is False
    assert is_looping_generation(normal_long_text, "length") is False

    records = [
        {
            "id": "r1",
            "gold": "1",
            "samples": [{"text": looping_text, "pred": None, "correct": False, "num_tokens": 4096, "finish_reason": "length"}],
        },
        {
            "id": "r2",
            "gold": "2",
            "samples": [{"text": normal_long_text, "pred": "2", "correct": True, "num_tokens": 4096, "finish_reason": "length"}],
        },
    ]
    metrics = compute_eval_metrics(records, compute_tr_ratio=False)
    assert metrics["truncated_rate"] == pytest.approx(1.0)
    assert metrics["loop_rate"] == pytest.approx(0.5)


