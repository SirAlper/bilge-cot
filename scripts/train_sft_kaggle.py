"""Faz 6.2: Kaggle single-T4 (16 GB) QLoRA SFT trainer (`--engine unsloth | peft`).

Strict rules:
- Sets `CUDA_VISIBLE_DEVICES=0` BEFORE any `torch` import.
- All heavy GPU imports (`torch`, `peft`, `bitsandbytes`, `unsloth`, `accelerate`) live inside functions.
- Uses `transformers.Trainer` + custom `MaskedCausalLMCollator` (no SFT wrapper trainer).
- NO Hugging Face push code; NO secret/token logging; `report_to="none"`.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from bilgecot.train.data import (
    compute_num_update_steps,
    compute_warmup_steps,
    config_sha256,
    load_subset_records,
    pad_batch,
    prepare_tokenized_examples,
    validate_disjoint_train_val,
)

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def _git_hash() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        if not sha:
            return "unknown"
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


class MaskedCausalLMCollator:
    """Right-pad pre-tokenized `{input_ids, labels, attention_mask}` with NO truncation."""

    def __init__(self, pad_token_id: int = 2) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict[str, Any]], *, as_tensors: bool = True) -> dict[str, Any]:
        padded = pad_batch(features, pad_token_id=self.pad_token_id)
        if not as_tensors:
            return padded
        import torch

        return {
            "input_ids": torch.tensor(padded["input_ids"], dtype=torch.long),
            "labels": torch.tensor(padded["labels"], dtype=torch.long),
            "attention_mask": torch.tensor(padded["attention_mask"], dtype=torch.long),
        }


class ThroughputTracker:
    """Track true processed tokens/sec excluding warmup steps, eval time, and checkpoint saves."""

    def __init__(
        self,
        *,
        warmup_steps: int = 2,
        completed_steps: int = 0,
        measured_steps: int = 0,
        measured_total_tokens: int = 0,
        measured_trained_tokens: int = 0,
        measured_elapsed_sec: float = 0.0,
    ) -> None:
        self.warmup_steps = int(warmup_steps)
        self.completed_steps = int(completed_steps)
        self.measured_steps = int(measured_steps)
        self.measured_total_tokens = int(measured_total_tokens)
        self.measured_trained_tokens = int(measured_trained_tokens)
        self.measured_elapsed_sec = float(measured_elapsed_sec)
        self._pending_total_tokens = 0
        self._pending_trained_tokens = 0

    def record_micro_batch(self, *, total_tokens: int, trained_tokens: int) -> None:
        self._pending_total_tokens += int(total_tokens)
        self._pending_trained_tokens += int(trained_tokens)

    def end_step(self, *, step_elapsed_sec: float) -> None:
        self.completed_steps += 1
        if self.completed_steps > self.warmup_steps and step_elapsed_sec > 0.0:
            self.measured_steps += 1
            self.measured_total_tokens += self._pending_total_tokens
            self.measured_trained_tokens += self._pending_trained_tokens
            self.measured_elapsed_sec += float(step_elapsed_sec)
        self._pending_total_tokens = 0
        self._pending_trained_tokens = 0

    def total_tok_per_sec(self) -> float:
        if self.measured_elapsed_sec <= 0.0 or self.measured_steps == 0:
            return 0.0
        return self.measured_total_tokens / self.measured_elapsed_sec

    def trained_tok_per_sec(self) -> float:
        if self.measured_elapsed_sec <= 0.0 or self.measured_steps == 0:
            return 0.0
        return self.measured_trained_tokens / self.measured_elapsed_sec

    def to_dict(self) -> dict[str, Any]:
        return {
            "warmup_steps": self.warmup_steps,
            "completed_steps": self.completed_steps,
            "measured_steps": self.measured_steps,
            "measured_total_tokens": self.measured_total_tokens,
            "measured_trained_tokens": self.measured_trained_tokens,
            "measured_elapsed_sec": self.measured_elapsed_sec,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, warmup_steps: int = 2) -> "ThroughputTracker":
        return cls(
            warmup_steps=int(data.get("warmup_steps", warmup_steps)),
            completed_steps=int(data.get("completed_steps", 0)),
            measured_steps=int(data.get("measured_steps", 0)),
            measured_total_tokens=int(data.get("measured_total_tokens", 0)),
            measured_trained_tokens=int(data.get("measured_trained_tokens", 0)),
            measured_elapsed_sec=float(data.get("measured_elapsed_sec", 0.0)),
        )


def verify_model_config(model_cfg: Any, *, transformers_version: str | None = None) -> dict[str, Any]:
    """Verify transformers>=5, vocab_size==144000, rope_theta==1000000, tie_word_embeddings==False."""
    if transformers_version is None:
        import transformers

        transformers_version = transformers.__version__
    major = int(str(transformers_version).split(".", 1)[0])
    if major < 5:
        raise ValueError(f"transformers>=5 required, got {transformers_version}")

    vocab_size = int(getattr(model_cfg, "vocab_size", 0))
    if vocab_size != 144000:
        raise ValueError(f"Expected vocab_size=144000, got {vocab_size}")

    tie_emb = bool(getattr(model_cfg, "tie_word_embeddings", True))
    if tie_emb is not False:
        raise ValueError(f"Expected tie_word_embeddings=False, got {tie_emb}")

    rope_theta = getattr(model_cfg, "rope_theta", None)
    if rope_theta is None:
        rope_params = getattr(model_cfg, "rope_parameters", None) or {}
        if isinstance(rope_params, dict):
            rope_theta = rope_params.get("rope_theta")
    if rope_theta is None or int(round(float(rope_theta))) != 1000000:
        raise ValueError(f"Expected rope_theta=1000000, got {rope_theta!r}")

    return {
        "transformers_version": str(transformers_version),
        "vocab_size": vocab_size,
        "rope_theta": int(round(float(rope_theta))),
        "tie_word_embeddings": tie_emb,
    }


def find_latest_valid_checkpoint(run_dir: Path) -> Path | None:
    """Return the highest-step `checkpoint-<step>` directory containing `trainer_state.json`."""
    rdir = Path(run_dir)
    if not rdir.is_dir():
        return None
    valid: list[tuple[int, Path]] = []
    for entry in rdir.iterdir():
        if not entry.is_dir():
            continue
        m = _CKPT_RE.match(entry.name)
        if not m:
            continue
        if (entry / "trainer_state.json").is_file():
            valid.append((int(m.group(1)), entry))
    if not valid:
        return None
    valid.sort(key=lambda item: item[0])
    return valid[-1][1]


def validate_resume_metadata(
    run_dir: Path,
    *,
    config_sha: str,
    data_sha: str,
    mode: str | None = None,
    engine: str | None = None,
) -> dict[str, Any]:
    """Raise ValueError if `run.json` config SHA, data SHA, mode, or engine changed on `--resume`."""
    meta_path = Path(run_dir) / "run.json"
    if not meta_path.is_file():
        return {}
    prev = json.loads(meta_path.read_text(encoding="utf-8"))
    prev_cfg = prev.get("config_sha256")
    prev_data = prev.get("data_sha256")
    if prev_cfg and prev_cfg != config_sha:
        raise ValueError(f"Resume config SHA mismatch: previous={prev_cfg}, current={config_sha}.")
    if prev_data and prev_data != data_sha:
        raise ValueError(f"Resume data SHA-256 mismatch: previous={prev_data}, current={data_sha}.")
    if mode is not None and prev.get("mode") is not None and prev.get("mode") != mode:
        raise ValueError(f"Resume mode mismatch: previous={prev.get('mode')!r}, current={mode!r}.")
    if engine is not None and prev.get("engine") is not None and prev.get("engine") != engine:
        raise ValueError(f"Resume engine mismatch: previous={prev.get('engine')!r}, current={engine!r}.")
    return prev


def select_longest_examples(examples: list[dict[str, Any]], *, n: int = 16) -> list[dict[str, Any]]:
    """Select the `n` longest tokenized examples deterministically."""
    ordered = sorted(examples, key=lambda ex: (-len(ex["input_ids"]), str(ex.get("id") or "")))
    return ordered[: max(0, int(n))]


def estimate_subset_hours(
    total_tok_per_sec: float,
    subset_tokens: dict[str, int],
    *,
    epochs: int = 3,
) -> dict[str, float]:
    """Estimate wall-clock hours for `epochs` of each subset given measured total tokens/sec."""
    if total_tok_per_sec <= 0:
        return {k: 0.0 for k in subset_tokens}
    return {
        name: round((int(tok) * epochs) / total_tok_per_sec / 3600.0, 2)
        for name, tok in subset_tokens.items()
    }


def compute_subset_token_counts(
    subsets_dir: Path,
    manifest_path: Path,
    tokenizer: Any,
    *,
    max_len: int = 4096,
) -> dict[str, int]:
    """Compute exact token totals directly from subset files listed in `manifest.json`."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out_map: dict[str, str] = manifest.get("output_sha256") or {}
    counts: dict[str, int] = {}
    for fname in sorted(out_map.keys()):
        if not fname.endswith(".jsonl"):
            continue
        stem = fname[:-6]
        if stem.startswith("val-") or stem.startswith("smoke-"):
            continue
        fpath = Path(subsets_dir) / fname
        if not fpath.is_file():
            continue
        recs, _ = load_subset_records(fpath, manifest_path=manifest_path, verify_sha=True)
        exs = prepare_tokenized_examples(recs, tokenizer, max_len=max_len, verify_contract=True)
        counts[stem] = sum(len(ex["input_ids"]) for ex in exs)
    return counts


def chunked_masked_lm_loss(
    hidden_states: Any,
    lm_head: Any,
    labels: Any,
    *,
    chunk_size: int = 512,
    num_items_in_batch: Any = None,
) -> Any:
    """Compute checkpointed shifted causal LM CE over `labels != -100` in sequence chunks."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    shift_hidden = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.size(-1))
    shift_labels = labels[:, 1:].contiguous().view(-1)
    active_idx = (shift_labels != -100).nonzero(as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return shift_hidden.sum() * 0.0

    def _chunk_ce(h_chunk: Any, t_chunk: Any) -> Any:
        lm_weight = getattr(lm_head, "weight", None)
        head_dtype = lm_weight.dtype if lm_weight is not None else None
        if head_dtype is None:
            first_param = next(lm_head.parameters(), None)
            head_dtype = first_param.dtype if first_param is not None else None
        if head_dtype is not None and h_chunk.dtype != head_dtype:
            h_chunk = h_chunk.to(head_dtype)
        logits_chunk = lm_head(h_chunk).float()
        return F.cross_entropy(logits_chunk, t_chunk, reduction="sum")

    total_loss = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
    total_count = int(active_idx.numel())
    lm_needs_grad = any(p.requires_grad for p in lm_head.parameters())
    for start in range(0, total_count, chunk_size):
        idx = active_idx[start : start + chunk_size]
        h_chunk = shift_hidden[idx]
        t_chunk = shift_labels[idx]
        if torch.is_grad_enabled() and (h_chunk.requires_grad or lm_needs_grad):
            chunk_loss = checkpoint(_chunk_ce, h_chunk, t_chunk, use_reentrant=False)
        else:
            chunk_loss = _chunk_ce(h_chunk, t_chunk)
        total_loss = total_loss + chunk_loss

    if num_items_in_batch is not None:
        if torch.is_tensor(num_items_in_batch):
            denom = num_items_in_batch.to(device=total_loss.device, dtype=torch.float32)
        else:
            denom = torch.tensor(float(num_items_in_batch), device=total_loss.device, dtype=torch.float32)
        return total_loss / torch.clamp(denom, min=1.0)
    return total_loss / float(total_count)


def prepare_kbit_model_keep_embeddings_fp16(model: Any, *, use_gradient_checkpointing: bool = True) -> Any:
    """Freeze base model, cast only LayerNorm/RMSNorm to fp32, keep embed_tokens and lm_head in fp16."""
    import torch

    for name, param in model.named_parameters():
        param.requires_grad = False
        low = name.lower()
        if "embed_tokens" in low or "lm_head" in low:
            if param.dtype != torch.float16:
                param.data = param.data.to(torch.float16)
        elif "norm" in low and param.is_floating_point() and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)

    if use_gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        elif hasattr(model, "get_input_embeddings"):
            emb = model.get_input_embeddings()
            if emb is not None:
                def _make_inputs_require_grad(_mod: Any, _inp: Any, output: Any) -> None:
                    output.requires_grad_(True)
                emb.register_forward_hook(_make_inputs_require_grad)
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    return model


def make_chunked_loss_trainer(
    *,
    engine: str,
    chunk_tokens: int,
    throughput_tracker: ThroughputTracker | None = None,
    **trainer_kwargs: Any,
) -> Any:
    """Build a `transformers.Trainer` using checkpointed chunked masked LM loss on the `peft` path."""
    from transformers import Trainer

    class _ChunkedLossTrainer(Trainer):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            if engine == "peft":
                self.model_accepts_loss_kwargs = True

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ):
            if throughput_tracker is not None and model.training:
                attn = inputs.get("attention_mask")
                inp_ids = inputs.get("input_ids")
                lbls = inputs.get("labels")
                tot_tok = int(attn.sum().item()) if attn is not None else (int(inp_ids.numel()) if inp_ids is not None else 0)
                trn_tok = int((lbls[:, 1:] != -100).sum().item()) if lbls is not None else 0
                throughput_tracker.record_micro_batch(total_tokens=tot_tok, trained_tokens=trn_tok)

            if engine != "peft":
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            labels = inputs["labels"]
            fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
                causal_lm = model.base_model.model
            else:
                causal_lm = model
            backbone = getattr(causal_lm, "model", causal_lm)
            outputs = backbone(**fwd_inputs)
            hidden = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state
            lm_head = getattr(causal_lm, "lm_head", None) or model.get_output_embeddings()
            loss = chunked_masked_lm_loss(
                hidden,
                lm_head,
                labels,
                chunk_size=chunk_tokens,
                num_items_in_batch=num_items_in_batch,
            )
            return (loss, outputs) if return_outputs else loss

    return _ChunkedLossTrainer(**trainer_kwargs)


def _count_trainable_params(model: Any) -> tuple[int, int]:
    trainable = 0
    total = 0
    for p in model.parameters():
        n = int(p.numel())
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total


def _load_model_and_lora(cfg: dict[str, Any], *, engine: str) -> Any:
    import torch

    lora_cfg = cfg["lora"]
    quant_cfg = cfg["quantization"]
    target_modules = list(lora_cfg["target_modules"])
    trainable_idx = list(lora_cfg.get("trainable_token_indices") or [])
    r = int(lora_cfg["r"])
    alpha = int(lora_cfg["alpha"])
    dropout = float(lora_cfg.get("dropout", 0.0))
    max_len = int(cfg["train"]["max_len"])
    model_id = str(cfg["model_id"])

    if engine == "unsloth":
        from unsloth import FastLanguageModel

        model, _ = FastLanguageModel.from_pretrained(
            model_name=model_id,
            max_seq_length=max_len,
            dtype=torch.float16,
            load_in_4bit=bool(quant_cfg.get("load_in_4bit", True)),
        )
        peft_kwargs: dict[str, Any] = {
            "r": r,
            "lora_alpha": alpha,
            "lora_dropout": dropout,
            "target_modules": target_modules,
            "use_gradient_checkpointing": "unsloth",
            "random_state": int(cfg["train"].get("seed", 0)),
        }
        if trainable_idx:
            peft_kwargs["trainable_token_indices"] = {"embed_tokens": trainable_idx}
        model = FastLanguageModel.get_peft_model(model, **peft_kwargs)
    elif engine == "peft":
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=bool(quant_cfg.get("load_in_4bit", True)),
            bnb_4bit_quant_type=str(quant_cfg.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=torch.float16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb,
            device_map={"": 0},
            dtype=torch.float16,
        )
        # Keep embed_tokens and lm_head in fp16 (saves ~2.4 GB vs prepare_model_for_kbit_training fp32 upcast)
        base = prepare_kbit_model_keep_embeddings_fp16(base, use_gradient_checkpointing=True)
        lora_kwargs: dict[str, Any] = {
            "r": r,
            "lora_alpha": alpha,
            "lora_dropout": dropout,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": target_modules,
        }
        if trainable_idx:
            lora_kwargs["trainable_token_indices"] = {"embed_tokens": trainable_idx}
        model = get_peft_model(base, LoraConfig(**lora_kwargs))
    else:
        raise ValueError(f"Unsupported engine: {engine!r} (expected 'unsloth' or 'peft')")

    # Keep LoRA adapter parameters in float32 for numerical stability on T4 fp16
    for name, param in model.named_parameters():
        if param.requires_grad and "lora_" in name and param.dtype != torch.float32:
            param.data = param.data.float()
    return model


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf/-Inf) with None so JSON stays valid."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_json_value(v) for v in value]
    return value


def build_safeguard_callback(
    *,
    run_dir: Path,
    metrics_path: Path,
    t0: float,
    max_seconds: float,
    stop_after_step: int | None,
    max_consecutive_nonfinite_grad: int = 10,
    tracker: ThroughputTracker | None = None,
    initial_skipped_steps: int = 0,
    initial_consecutive_nonfinite_grad: int = 0,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    """Create the safeguard TrainerCallback, shared status flags, and step loss buffer."""
    from transformers import TrainerCallback

    step_losses: list[dict[str, Any]] = []
    state_flags: dict[str, Any] = {
        "status": "completed",
        "nan_detected": False,
        "last_good_ckpt": None,
        "skipped_steps": int(initial_skipped_steps),
        "consecutive_nonfinite_grad": int(initial_consecutive_nonfinite_grad),
        "step_t0": None,
    }

    class _SafeguardCallback(TrainerCallback):
        def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            state_flags["step_t0"] = time.monotonic()
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            st0 = state_flags.get("step_t0")
            if st0 is not None:
                if tracker is not None:
                    tracker.end_step(step_elapsed_sec=time.monotonic() - st0)
                state_flags["step_t0"] = None
            elapsed = time.monotonic() - t0
            if elapsed >= max_seconds - 120.0:
                state_flags["status"] = "partial"
                control.should_save = True
                control.should_training_stop = True
            if stop_after_step is not None and int(state.global_step) >= int(stop_after_step):
                state_flags["status"] = "interrupted_smoke"
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
            if not logs:
                return control
            loss_val = logs.get("loss")
            grad_norm_val = logs.get("grad_norm")
            loss_bad = loss_val is not None and not math.isfinite(float(loss_val))
            gn_bad = grad_norm_val is not None and not math.isfinite(float(grad_norm_val))

            if loss_bad:
                last_good = find_latest_valid_checkpoint(run_dir)
                state_flags["nan_detected"] = True
                state_flags["status"] = "failed_nan"
                state_flags["last_good_ckpt"] = str(last_good) if last_good is not None else ""
                control.should_save = False
                control.should_evaluate = False
                control.should_training_stop = True
                print(
                    f"Non-finite loss detected at step {state.global_step} (loss={loss_val}); "
                    f"stopping without saving checkpoint. Last good checkpoint: {state_flags['last_good_ckpt'] or 'none'}."
                )
            elif gn_bad:
                state_flags["skipped_steps"] += 1
                state_flags["consecutive_nonfinite_grad"] += 1
                if state_flags["consecutive_nonfinite_grad"] >= int(max_consecutive_nonfinite_grad):
                    last_good = find_latest_valid_checkpoint(run_dir)
                    state_flags["nan_detected"] = True
                    state_flags["status"] = "failed_nan"
                    state_flags["last_good_ckpt"] = str(last_good) if last_good is not None else ""
                    control.should_save = False
                    control.should_evaluate = False
                    control.should_training_stop = True
                    print(
                        f"Hit {state_flags['consecutive_nonfinite_grad']} consecutive non-finite grad_norm steps "
                        f"at step {state.global_step}; stopping without saving checkpoint. "
                        f"Last good checkpoint: {state_flags['last_good_ckpt'] or 'none'}."
                    )
            else:
                if grad_norm_val is not None:
                    state_flags["consecutive_nonfinite_grad"] = 0
                if loss_val is not None:
                    step_losses.append({"step": int(state.global_step), "loss": float(loss_val)})

            rec = {"step": int(state.global_step), "elapsed_sec": round(time.monotonic() - t0, 2), **logs}
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
            return control

    return _SafeguardCallback(), state_flags, step_losses


def _write_smoke_report(path: Path, info: dict[str, Any]) -> None:
    lines = [
        "# Faz 6.2.0: Kaggle Tek T4 QLoRA Duman Testi (`reports/kaggle_smoke.md`)",
        "",
        f"- **Run ID:** `{info['run_id']}` · **Engine:** `{info['engine']}` · **Git:** `{info['git_hash']}`",
        f"- **Tepe GPU belleği (eğitim):** `{info.get('peak_train_gpu_gb', info['peak_gpu_gb'])}` GB",
        f"- **Tepe GPU belleği (val-200 değerlendirme, en uzun 2):** `{info.get('peak_eval_gpu_gb', 0.0)}` GB",
        f"- **Tepe GPU belleği (iki aşamanın en büyüğü):** `{info['peak_gpu_gb']}` GB",
        f"- **Atlanan adım (`skipped_steps`):** `{info.get('skipped_steps', 0)}`",
        f"- **Eğitilen token/sn (ısınma/eval/save hariç):** `{info['trained_tok_per_sec']}` · **Toplam token/sn:** `{info['total_tok_per_sec']}`",
        f"- **Eğitilebilir parametre:** `{info['trainable_params']:,}` / `{info['total_params']:,}`",
        f"- **Kes + resume testi (adım {info['interrupt_at_step']} → {info['max_steps']}):** `{info['resume_ok']}`",
        "",
        "## Adım Kayıpları",
        "",
        f"`{json.dumps(_sanitize_json_value(info['step_losses']), ensure_ascii=False, allow_nan=False)}`",
        "",
        "## Küme Başına 3 Tur Tahmini Süre (saat)",
        "",
        "| Küme | Token | Tahmini 3 Tur (saat) |",
        "|---|---:|---:|",
    ]
    tok_map = info.get("subset_tokens", {})
    for name, hrs in sorted(info.get("estimated_hours_3ep", {}).items()):
        lines.append(f"| `{name}` | {tok_map.get(name, 0):,} | {hrs:.2f} |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_trainer_loop(
    *,
    model: Any,
    train_ex: list[dict[str, Any]],
    val_ex: list[dict[str, Any]],
    run_dir: Path,
    engine: str,
    mode: str,
    subset_name: str,
    cfg: dict[str, Any],
    c_sha: str,
    data_sha: str,
    max_hours: float,
    resume_ckpt: Path | None = None,
    prev_throughput: dict[str, Any] | None = None,
    initial_skipped_steps: int = 0,
    initial_consecutive_nonfinite_grad: int = 0,
    max_steps_override: int | None = None,
    grad_accum_override: int | None = None,
    stop_after_step: int | None = None,
    use_cpu: bool = False,
    fp16: bool = True,
    verify_cfg: bool = True,
) -> dict[str, Any]:
    """Core training loop shared by CLI execution and unit tests."""
    import torch
    from transformers import TrainingArguments

    train_cfg = cfg["train"]
    seed = int(train_cfg.get("seed", 0))
    bs = int(train_cfg.get("per_device_train_batch_size", 1))
    grad_accum = int(grad_accum_override or train_cfg.get("gradient_accumulation_steps", 16))
    epochs = int(train_cfg.get("num_train_epochs", 3))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.03))
    chunk_tokens = int(train_cfg.get("chunked_loss_tokens", 512))
    measure_warmup = int(train_cfg.get("throughput_warmup_steps", 2))
    max_consec_grad = int(train_cfg.get("max_consecutive_nonfinite_grad", 10))

    model_checks = verify_model_config(model.config) if verify_cfg else {}
    trainable_params, total_params = _count_trainable_params(model)
    if verify_cfg:
        print(f"Model checks: {model_checks}")
        print(f"Trainable params: {trainable_params:,} / {total_params:,}")

    total_updates = (
        int(max_steps_override)
        if max_steps_override is not None
        else compute_num_update_steps(len(train_ex), batch_size=bs, grad_accum=grad_accum, epochs=epochs)
    )
    warmup_steps = compute_warmup_steps(total_updates, warmup_ratio=warmup_ratio)

    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    t0 = time.monotonic()
    max_seconds = float(max_hours) * 3600.0
    tracker = (
        ThroughputTracker.from_dict(prev_throughput, warmup_steps=measure_warmup)
        if prev_throughput
        else ThroughputTracker(warmup_steps=measure_warmup)
    )
    safeguard_cb, state_flags, step_losses = build_safeguard_callback(
        run_dir=run_dir,
        metrics_path=metrics_path,
        t0=t0,
        max_seconds=max_seconds,
        stop_after_step=stop_after_step,
        max_consecutive_nonfinite_grad=max_consec_grad,
        tracker=tracker,
        initial_skipped_steps=initial_skipped_steps,
        initial_consecutive_nonfinite_grad=initial_consecutive_nonfinite_grad,
    )

    meta = {
        "run_id": run_dir.name,
        "git_hash": _git_hash(),
        "seed": seed,
        "engine": engine,
        "mode": mode,
        "subset": subset_name,
        "config_sha256": c_sha,
        "data_sha256": data_sha,
        "model_checks": model_checks,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "status": "running",
        "skipped_steps": int(state_flags["skipped_steps"]),
        "consecutive_nonfinite_grad": int(state_flags["consecutive_nonfinite_grad"]),
        "throughput": tracker.to_dict(),
        "config": cfg,
    }
    (run_dir / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    t_args = TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        max_steps=int(max_steps_override) if max_steps_override is not None else -1,
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        warmup_steps=warmup_steps,
        fp16=bool(fp16 and not use_cpu),
        bf16=False,
        use_cpu=use_cpu,
        logging_steps=1,
        logging_nan_inf_filter=False,
        prediction_loss_only=True,
        save_steps=int(train_cfg.get("save_steps", 20)) if stop_after_step is None else int(stop_after_step),
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        eval_strategy="epoch" if mode != "smoke" else "no",
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        report_to="none",
        seed=seed,
        remove_unused_columns=False,
    )

    trainer = make_chunked_loss_trainer(
        engine=engine,
        chunk_tokens=chunk_tokens,
        throughput_tracker=tracker,
        model=model,
        args=t_args,
        train_dataset=train_ex,
        eval_dataset=val_ex if mode != "smoke" else None,
        data_collator=MaskedCausalLMCollator(pad_token_id=2),
        callbacks=[safeguard_cb],
    )
    if torch.cuda.is_available() and not use_cpu:
        torch.cuda.reset_peak_memory_stats()

    trainer.train(resume_from_checkpoint=str(resume_ckpt) if resume_ckpt is not None else None)
    elapsed = time.monotonic() - t0

    peak_train_gpu_gb = 0.0
    if torch.cuda.is_available() and not use_cpu:
        peak_train_gpu_gb = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3)

    peak_eval_gpu_gb = 0.0
    if mode == "smoke" and stop_after_step is None and not state_flags["nan_detected"] and val_ex:
        eval_longest_2 = select_longest_examples(val_ex, n=2)
        if torch.cuda.is_available() and not use_cpu:
            torch.cuda.reset_peak_memory_stats()
        trainer.evaluate(eval_dataset=eval_longest_2)
        if torch.cuda.is_available() and not use_cpu:
            peak_eval_gpu_gb = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3)

    if state_flags["status"] == "completed":
        model.save_pretrained(str(run_dir / "adapter"))

    meta.update(
        {
            "status": state_flags["status"],
            "nan_detected": state_flags["nan_detected"],
            "last_good_ckpt": state_flags["last_good_ckpt"] or str(find_latest_valid_checkpoint(run_dir) or ""),
            "skipped_steps": int(state_flags["skipped_steps"]),
            "consecutive_nonfinite_grad": int(state_flags["consecutive_nonfinite_grad"]),
            "elapsed_sec": round(elapsed, 2),
            "peak_train_gpu_gb": peak_train_gpu_gb,
            "peak_eval_gpu_gb": peak_eval_gpu_gb,
            "peak_gpu_gb": round(max(peak_train_gpu_gb, peak_eval_gpu_gb), 3),
            "throughput": tracker.to_dict(),
            "total_tok_per_sec": round(tracker.total_tok_per_sec(), 2),
            "trained_tok_per_sec": round(tracker.trained_tok_per_sec(), 2),
            "step_losses": step_losses,
        }
    )
    (run_dir / "run.json").write_text(
        json.dumps(_sanitize_json_value(meta), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return meta


def _run_trainer(
    *,
    cfg: dict[str, Any],
    engine: str,
    mode: str,
    subset_name: str,
    subsets_dir: Path,
    manifest_path: Path,
    tokenizer_dir: Path,
    run_dir: Path,
    resume: bool,
    max_hours: float,
    max_steps_override: int | None = None,
    grad_accum_override: int | None = None,
    stop_after_step: int | None = None,
) -> dict[str, Any]:
    if engine == "unsloth":
        import unsloth  # noqa: F401  # MUST precede transformers/peft

    from transformers import AutoTokenizer

    if not Path(tokenizer_dir).is_dir():
        raise FileNotFoundError(f"Tokenizer directory not found: {tokenizer_dir}")

    train_cfg = cfg["train"]
    max_len = int(train_cfg.get("max_len", 4096))

    train_path = subsets_dir / f"{subset_name}.jsonl"
    val_path = subsets_dir / f"{cfg.get('val_subset', 'val-200')}.jsonl"
    train_recs, data_sha = load_subset_records(train_path, manifest_path=manifest_path, verify_sha=True)
    val_recs, _ = load_subset_records(val_path, manifest_path=manifest_path, verify_sha=True)
    validate_disjoint_train_val(train_recs, val_recs)

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    train_ex = prepare_tokenized_examples(train_recs, tokenizer, max_len=max_len, verify_contract=True)
    val_ex = prepare_tokenized_examples(val_recs, tokenizer, max_len=max_len, verify_contract=True)

    if mode == "smoke":
        train_ex = select_longest_examples(train_ex, n=int(cfg["smoke"].get("longest_n", 16)))

    c_sha = config_sha256(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    prev_throughput: dict[str, Any] | None = None
    initial_skipped_steps = 0
    initial_consecutive_nonfinite_grad = 0
    if resume:
        prev_meta = validate_resume_metadata(run_dir, config_sha=c_sha, data_sha=data_sha, mode=mode, engine=engine)
        resume_ckpt = find_latest_valid_checkpoint(run_dir)
        if resume_ckpt is None:
            raise FileNotFoundError(f"--resume requested but no valid checkpoint-* found in {run_dir}")
        prev_throughput = prev_meta.get("throughput")
        initial_skipped_steps = int(prev_meta.get("skipped_steps", 0))
        initial_consecutive_nonfinite_grad = int(prev_meta.get("consecutive_nonfinite_grad", 0))
    else:
        resume_ckpt = None

    model = _load_model_and_lora(cfg, engine=engine)
    return run_trainer_loop(
        model=model,
        train_ex=train_ex,
        val_ex=val_ex,
        run_dir=run_dir,
        engine=engine,
        mode=mode,
        subset_name=subset_name,
        cfg=cfg,
        c_sha=c_sha,
        data_sha=data_sha,
        max_hours=max_hours,
        resume_ckpt=resume_ckpt,
        prev_throughput=prev_throughput,
        initial_skipped_steps=initial_skipped_steps,
        initial_consecutive_nonfinite_grad=initial_consecutive_nonfinite_grad,
        max_steps_override=max_steps_override,
        grad_accum_override=grad_accum_override,
        stop_after_step=stop_after_step,
    )


def run_smoke_subprocesses(
    *,
    config_path: Path,
    cfg: dict[str, Any],
    engine: str,
    subset: str,
    subsets_dir: Path,
    tokenizer_dir: Path,
    run_id: str,
    max_hours: float,
) -> dict[str, Any]:
    """Run smoke stages (`first` then `resume`) in two fresh subprocesses (no torch/model in parent)."""
    sm_cfg = cfg["smoke"]
    interrupt_step = int(sm_cfg.get("interrupt_at_step", 5))
    max_steps = int(sm_cfg.get("max_steps", 10))
    run_dir = Path(cfg.get("outputs_dir", "outputs/runs")) / run_id
    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--config",
        str(config_path),
        "--engine",
        engine,
        "--mode",
        "smoke",
        "--subset",
        subset,
        "--subsets-dir",
        str(subsets_dir),
        "--tokenizer-dir",
        str(tokenizer_dir),
        "--run-id",
        run_id,
        "--max-hours",
        str(max_hours),
    ]

    p1 = subprocess.run(base_cmd + ["--smoke-stage", "first"], check=False)
    if p1.returncode != 0:
        raise SystemExit(p1.returncode)
    s1_meta_path = run_dir / "run.json"
    s1_meta = json.loads(s1_meta_path.read_text(encoding="utf-8")) if s1_meta_path.is_file() else {}

    p2 = subprocess.run(base_cmd + ["--smoke-stage", "resume"], check=False)
    if p2.returncode != 0:
        raise SystemExit(p2.returncode)
    s2_meta_path = run_dir / "run.json"
    s2_meta = json.loads(s2_meta_path.read_text(encoding="utf-8")) if s2_meta_path.is_file() else {}

    peak_train = max(float(s1_meta.get("peak_train_gpu_gb", 0.0)), float(s2_meta.get("peak_train_gpu_gb", 0.0)))
    peak_eval = max(float(s1_meta.get("peak_eval_gpu_gb", 0.0)), float(s2_meta.get("peak_eval_gpu_gb", 0.0)))
    peak_gpu = max(
        peak_train,
        peak_eval,
        float(s1_meta.get("peak_gpu_gb", 0.0)),
        float(s2_meta.get("peak_gpu_gb", 0.0)),
    )
    skipped_steps = max(int(s1_meta.get("skipped_steps", 0)), int(s2_meta.get("skipped_steps", 0)))
    subset_tokens = s2_meta.get("subset_tokens") or {}
    merged = dict(s2_meta)
    merged.update(
        {
            "run_id": run_id,
            "engine": engine,
            "interrupt_at_step": interrupt_step,
            "max_steps": max_steps,
            "resume_ok": s2_meta.get("status") == "completed",
            "peak_train_gpu_gb": round(peak_train, 3),
            "peak_eval_gpu_gb": round(peak_eval, 3),
            "peak_gpu_gb": round(peak_gpu, 3),
            "skipped_steps": skipped_steps,
            "subset_tokens": subset_tokens,
            "estimated_hours_3ep": estimate_subset_hours(
                float(s2_meta.get("total_tok_per_sec", 0.0)), subset_tokens, epochs=3
            ),
        }
    )
    _write_smoke_report(Path(sm_cfg.get("report_path", "reports/kaggle_smoke.md")), merged)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Faz 6.2 Kaggle single-T4 QLoRA SFT trainer.")
    parser.add_argument("--config", type=Path, default=Path("configs/sft/kaggle_qlora.yaml"))
    parser.add_argument("--engine", choices=["unsloth", "peft"], default=None)
    parser.add_argument("--mode", choices=["smoke", "train"], default="train")
    parser.add_argument("--smoke-stage", choices=["first", "resume"], default=None)
    parser.add_argument("--subset", type=str, default="S1K-mid")
    parser.add_argument("--subsets-dir", type=Path, default=None)
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-hours", type=float, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    engine = args.engine or str(cfg.get("engine", "unsloth"))
    max_hours = float(args.max_hours if args.max_hours is not None else cfg.get("max_hours", 8.0))
    subsets_dir = args.subsets_dir or Path(cfg["subsets_dir"])
    tokenizer_dir = args.tokenizer_dir or Path(cfg["tokenizer_dir"])
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(f"Tokenizer directory not found: {tokenizer_dir}")
    manifest_path = subsets_dir / "manifest.json"
    rid = args.run_id or f"{args.subset}_{engine}_{args.mode}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(cfg.get("outputs_dir", "outputs/runs")) / rid

    if args.mode == "smoke":
        if args.smoke_stage is None:
            run_smoke_subprocesses(
                config_path=args.config,
                cfg=cfg,
                engine=engine,
                subset=args.subset,
                subsets_dir=subsets_dir,
                tokenizer_dir=tokenizer_dir,
                run_id=rid,
                max_hours=max_hours,
            )
            return

        sm_cfg = cfg["smoke"]
        interrupt_step = int(sm_cfg.get("interrupt_at_step", 5))
        max_steps = int(sm_cfg.get("max_steps", 10))
        g_acc = int(sm_cfg.get("gradient_accumulation_steps", 2))
        if args.smoke_stage == "first":
            res = _run_trainer(
                cfg=cfg,
                engine=engine,
                mode="smoke",
                subset_name=args.subset,
                subsets_dir=subsets_dir,
                manifest_path=manifest_path,
                tokenizer_dir=tokenizer_dir,
                run_dir=run_dir,
                resume=False,
                max_hours=max_hours,
                max_steps_override=max_steps,
                grad_accum_override=g_acc,
                stop_after_step=interrupt_step,
            )
            if res.get("nan_detected"):
                raise SystemExit(1)
            return

        res = _run_trainer(
            cfg=cfg,
            engine=engine,
            mode="smoke",
            subset_name=args.subset,
            subsets_dir=subsets_dir,
            manifest_path=manifest_path,
            tokenizer_dir=tokenizer_dir,
            run_dir=run_dir,
            resume=True,
            max_hours=max_hours,
            max_steps_override=max_steps,
            grad_accum_override=g_acc,
            stop_after_step=None,
        )
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        res["subset_tokens"] = compute_subset_token_counts(
            subsets_dir,
            manifest_path,
            tok,
            max_len=int(cfg["train"].get("max_len", 4096)),
        )
        (run_dir / "run.json").write_text(
            json.dumps(_sanitize_json_value(res), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        if res.get("nan_detected"):
            raise SystemExit(1)
        return

    res = _run_trainer(
        cfg=cfg,
        engine=engine,
        mode="train",
        subset_name=args.subset,
        subsets_dir=subsets_dir,
        manifest_path=manifest_path,
        tokenizer_dir=tokenizer_dir,
        run_dir=run_dir,
        resume=args.resume,
        max_hours=max_hours,
    )
    if res.get("nan_detected"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
