"""Faz 6.1: Mac MLX 4-bit SFT smoke test (pipeline validation only; <= 10 min).

Calls `mlx_lm.tuner.trainer.train` with custom `iterate_batches` and masked cross-entropy
loss so loss is computed ONLY where `labels != -100`.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import yaml

from bilgecot.chat_template import render_chat
from bilgecot.train.data import (
    config_sha256,
    load_subset_records,
    pad_batch,
    prepare_tokenized_examples,
)


def _git_hash() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        if not sha:
            return "unknown"
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def make_masked_mlx_batches(
    examples: list[dict[str, Any]],
    *,
    batch_size: int = 1,
    pad_token_id: int = 2,
    seed: int = 0,
    infinite: bool = False,
) -> Iterator[tuple[list[list[int]], list[list[int]]]]:
    """Yield `(input_ids, labels)` Python-list batches with deterministic shuffle and `-100` padding."""
    if not examples:
        return
    rng = random.Random(seed)
    order = list(range(len(examples)))
    while True:
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = [examples[i] for i in order[start : start + batch_size]]
            padded = pad_batch(chunk, pad_token_id=pad_token_id)
            yield padded["input_ids"], padded["labels"]
        if not infinite:
            break


def iterate_mlx_batches(
    dataset: Any,
    batch_size: int,
    max_seq_length: int,
    loop: bool = False,
    seed: int | None = None,
    comm_group: Any = None,
) -> Iterator[tuple[Any, Any]]:
    """Match `mlx_lm.tuner.trainer.iterate_batches` signature; yield `(mx.array, mx.array)` pairs."""
    import mlx.core as mx

    effective_seed = 0 if seed is None else int(seed)
    rank = comm_group.rank() if comm_group is not None and hasattr(comm_group, "rank") else 0
    world_size = comm_group.size() if comm_group is not None and hasattr(comm_group, "size") else 1
    items = list(dataset)
    if world_size > 1:
        items = items[rank::world_size]
    if not items:
        return

    for ex in items:
        if len(ex["input_ids"]) > int(max_seq_length):
            raise ValueError(
                f"Example {ex.get('id')!r} length {len(ex['input_ids'])} exceeds max_seq_length={max_seq_length}"
            )

    for inputs, labels in make_masked_mlx_batches(
        items,
        batch_size=int(batch_size),
        pad_token_id=2,
        seed=effective_seed,
        infinite=bool(loop),
    ):
        yield mx.array(inputs, dtype=mx.int32), mx.array(labels, dtype=mx.int32)


def _build_mlx_loss_fn():
    """Return `loss(model, input_ids, labels)` matching `mlx_lm`'s `loss(model, *batch)` call."""
    import mlx.core as mx
    import mlx.nn as nn

    def _masked_loss(model: Any, input_ids: Any, labels: Any) -> tuple[Any, Any]:
        logits = model(input_ids[:, :-1])
        targets = labels[:, 1:]
        active_mask = (targets != -100).astype(mx.float32)
        safe_targets = mx.where(targets != -100, targets, mx.zeros_like(targets))
        ce = nn.losses.cross_entropy(logits, safe_targets, reduction="none")
        tok_count = active_mask.sum()
        ntoks = mx.maximum(tok_count, mx.array(1.0))
        loss = (ce * active_mask).sum() / ntoks
        return loss, tok_count.astype(mx.int32)

    return _masked_loss


def _evaluate_subset_loss(model: Any, examples: list[dict[str, Any]], loss_fn: Any) -> float:
    import mlx.core as mx

    total_loss = 0.0
    total_toks = 0.0
    for ex in examples:
        padded = pad_batch([ex], pad_token_id=2)
        inp = mx.array(padded["input_ids"], dtype=mx.int32)
        lbl = mx.array(padded["labels"], dtype=mx.int32)
        loss, ntoks = loss_fn(model, inp, lbl)
        mx.eval(loss, ntoks)
        n = float(ntoks.item())
        total_loss += float(loss.item()) * n
        total_toks += n
    return (total_loss / total_toks) if total_toks > 0 else 0.0


def run_smoke_mlx(cfg: dict[str, Any], *, run_id: str | None = None) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.optimizers as optim
    import mlx_lm
    from mlx_lm.tuner.trainer import TrainingArgs, TrainingCallback, train
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from transformers import AutoTokenizer

    mx.random.seed(int(cfg.get("seed", 0)))
    t0 = time.monotonic()
    max_seconds = float(cfg.get("max_minutes", 10)) * 60.0

    subset_path = Path(cfg["subset_path"])
    manifest_path = Path(cfg["manifest_path"])
    records, data_sha = load_subset_records(subset_path, manifest_path=manifest_path, verify_sha=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer_dir"])
    examples = prepare_tokenized_examples(
        records,
        tokenizer,
        max_len=int(cfg["max_len"]),
        verify_contract=True,
    )
    eval_n = min(int(cfg.get("eval_samples", 8)), len(examples))
    eval_examples = examples[:eval_n]

    model, gen_tokenizer = mlx_lm.load(cfg["model_path"])
    model.freeze()
    linear_to_lora_layers(
        model,
        num_layers=int(cfg.get("num_layers", 8)),
        config={
            "rank": int(cfg.get("lora_rank", 8)),
            "scale": float(cfg.get("lora_alpha", 16)) / float(cfg.get("lora_rank", 8)),
            "dropout": float(cfg.get("lora_dropout", 0.0)),
        },
    )

    loss_fn = _build_mlx_loss_fn()
    pre_loss = _evaluate_subset_loss(model, eval_examples, loss_fn)

    step_losses: list[dict[str, Any]] = []
    timed_out = False

    class _SmokeCallback(TrainingCallback):
        def on_train_loss_report(self, train_info: dict[str, Any]) -> None:
            nonlocal timed_out
            elapsed = time.monotonic() - t0
            step_losses.append(
                {
                    "iter": int(train_info.get("iteration", len(step_losses) + 1)),
                    "loss": float(train_info.get("train_loss", 0.0)),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            if elapsed > max_seconds:
                timed_out = True
                raise TimeoutError(f"Exceeded max_minutes={cfg.get('max_minutes', 10)}")

    batch_size = int(cfg.get("batch_size", 1))
    iters = int(cfg.get("iters", 20))
    seed = int(cfg.get("seed", 0))

    def _iterate_with_seed(
        dataset: Any,
        batch_size: int,
        max_seq_length: int,
        loop: bool = False,
        seed: int | None = None,
        comm_group: Any = None,
    ) -> Iterator[tuple[Any, Any]]:
        return iterate_mlx_batches(
            dataset,
            batch_size=batch_size,
            max_seq_length=max_seq_length,
            loop=loop,
            seed=seed if seed is not None else int(cfg.get("seed", 0)),
            comm_group=comm_group,
        )

    out_root = Path(cfg.get("outputs_dir", "outputs/runs"))
    rid = run_id or f"smoke_mlx_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run_dir = out_root / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = run_dir / "adapters.safetensors"

    args = TrainingArgs(
        batch_size=batch_size,
        iters=iters,
        val_batches=0,
        steps_per_report=1,
        steps_per_eval=iters + 1,
        steps_per_save=iters,
        max_seq_length=int(cfg["max_len"]),
        adapter_file=str(adapter_file),
        grad_checkpoint=bool(cfg.get("grad_checkpoint", True)),
    )
    optimizer = optim.AdamW(learning_rate=float(cfg.get("learning_rate", 1e-4)))

    try:
        train(
            model=model,
            optimizer=optimizer,
            train_dataset=examples,
            val_dataset=None,
            args=args,
            loss=loss_fn,
            iterate_batches=_iterate_with_seed,
            training_callback=_SmokeCallback(),
        )
    except TimeoutError:
        timed_out = True

    post_loss = _evaluate_subset_loss(model, eval_examples, loss_fn)

    # Generate up to max_new_tokens (256) on 2 short prompts with repetition_penalty=1.0
    generations: list[dict[str, Any]] = []
    max_new_tok = int(cfg.get("max_new_tokens", 256))
    rep_pen = float(cfg.get("repetition_penalty", 1.0))
    if abs(rep_pen - 1.0) > 1e-6:
        raise ValueError(f"repetition_penalty must be 1.0, got {rep_pen}")
    if not timed_out:
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=0.0, top_p=1.0)
        for p_txt in cfg.get("gen_prompts") or []:
            prompt = render_chat(
                [{"role": "user", "content": p_txt}],
                enable_thinking=True,
                add_generation_prompt=True,
            )
            out_txt = mlx_lm.generate(
                model,
                gen_tokenizer,
                prompt=prompt,
                max_tokens=max_new_tok,
                sampler=sampler,
                verbose=False,
            )
            generations.append({"prompt": p_txt, "output": out_txt})

    peak_mem_gb = None
    try:
        peak_mem_gb = round(float(mx.get_peak_memory()) / (1024**3), 3)
    except Exception:
        pass

    result = {
        "run_id": rid,
        "git_hash": _git_hash(),
        "seed": seed,
        "config_sha256": config_sha256(cfg),
        "data_sha256": data_sha,
        "timed_out": timed_out,
        "pre_loss_8": round(pre_loss, 5),
        "post_loss_8": round(post_loss, 5),
        "step_losses": step_losses,
        "peak_memory_gb": peak_mem_gb,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "generations": generations,
        "config": cfg,
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Faz 6.1 Mac MLX 4-bit smoke test.")
    parser.add_argument("--config", type=Path, default=Path("configs/sft/smoke_mlx.yaml"))
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    res = run_smoke_mlx(cfg, run_id=args.run_id)
    print(
        f"[{res['run_id']}] pre_loss={res['pre_loss_8']:.4f} -> post_loss={res['post_loss_8']:.4f} "
        f"| elapsed={res['elapsed_sec']}s | peak_gb={res['peak_memory_gb']} | timed_out={res['timed_out']}"
    )


if __name__ == "__main__":
    main()
