"""Text-generation backends (mlx, vllm, mock).

Backends ONLY generate raw text from prompts; prompt formatting and answer extraction
are shared identically across all backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(slots=True)
class GenerationResult:
    text: str
    num_tokens: int
    finish_reason: str  # "stop" | "length"
    generation_tps: float | None = None


def truncate_on_stop(text: str, stop_sequences: list[str]) -> tuple[str, bool]:
    """Truncate text at the earliest occurrence of any stop sequence."""
    earliest_idx: int | None = None
    for stop in stop_sequences:
        if not stop:
            continue
        idx = text.find(stop)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
    if earliest_idx is not None:
        return text[:earliest_idx], True
    return text, False


def encode_prompt_ids(tokenizer: Any, prompt: str, *, add_bos: bool) -> list[int]:
    """Encode prompt into token IDs using identical BOS handling across MLX and vLLM."""
    ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if add_bos:
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if bos_id is not None and (not ids or ids[0] != int(bos_id)):
            ids = [int(bos_id)] + ids
    return ids


class GenerationBackend(Protocol):
    tokenizer: Any
    supports_batch: bool

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        stop_sequences: list[str],
        seed: int,
        add_bos: bool,
    ) -> GenerationResult: ...


class MockBackend:
    """Deterministic mock backend for unit tests (supports sequential or batched mode)."""

    def __init__(self, responses: list[str], *, supports_batch: bool = False) -> None:
        self._responses = list(responses)
        self._idx = 0
        self.tokenizer = None
        self.supports_batch = supports_batch
        self.batch_calls = 0
        self.last_batch_size = 0
        self.batch_sizes: list[int] = []

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        stop_sequences: list[str],
        seed: int,
        add_bos: bool,
    ) -> GenerationResult:
        if self._idx >= len(self._responses):
            raise RuntimeError("MockBackend exhausted")
        raw = self._responses[self._idx]
        self._idx += 1
        text, hit_stop = truncate_on_stop(raw, stop_sequences)
        return GenerationResult(
            text=text,
            num_tokens=len(text.split()),
            finish_reason="stop" if hit_stop or len(text.split()) < max_new_tokens else "length",
        )

    def generate_batch(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        stop_sequences: list[str],
        seed: int,
        add_bos: bool,
        num_samples: int = 1,
    ) -> list[list[GenerationResult]]:
        self.batch_calls += 1
        self.last_batch_size = len(prompts)
        self.batch_sizes.append(len(prompts))
        all_results: list[list[GenerationResult]] = []
        for idx, prompt in enumerate(prompts):
            row_samples = [
                self.generate(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    stop_sequences=stop_sequences,
                    seed=seed + idx * 1000 + s_idx,
                    add_bos=add_bos,
                )
                for s_idx in range(num_samples)
            ]
            all_results.append(row_samples)
        return all_results


class MLXBackend:
    """Sequential Apple Silicon MLX backend via `mlx_lm` (Mac smoke tests only)."""

    supports_batch: bool = False

    def __init__(self, model_path: str) -> None:
        import mlx_lm

        self.model_path = model_path
        self.model, self.tokenizer = mlx_lm.load(model_path)

    def _encode_prompt(self, prompt: str, *, add_bos: bool) -> list[int]:
        return encode_prompt_ids(self.tokenizer, prompt, add_bos=add_bos)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        stop_sequences: list[str],
        seed: int,
        add_bos: bool,
    ) -> GenerationResult:
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        mx.random.seed(seed)
        prompt_ids = self._encode_prompt(prompt, add_bos=add_bos)

        sampler = make_sampler(temp=float(temperature), top_p=float(top_p))
        logits_processors = None
        if abs(float(repetition_penalty) - 1.0) > 1e-6:
            logits_processors = make_logits_processors(
                repetition_penalty=float(repetition_penalty),
                repetition_context_size=64,
            )

        accumulated = ""
        num_tokens = 0
        finish_reason = "length"
        last_tps: float | None = None

        for resp in mlx_lm.stream_generate(
            self.model,
            self.tokenizer,
            prompt_ids,
            max_tokens=int(max_new_tokens),
            sampler=sampler,
            logits_processors=logits_processors,
        ):
            accumulated += resp.text
            num_tokens = int(resp.generation_tokens)
            last_tps = float(resp.generation_tps) if resp.generation_tps else last_tps

            trimmed, hit_stop = truncate_on_stop(accumulated, stop_sequences)
            if hit_stop:
                accumulated = trimmed
                finish_reason = "stop"
                break
            if resp.finish_reason == "stop":
                finish_reason = "stop"
                break

        if finish_reason != "stop" and num_tokens < max_new_tokens:
            finish_reason = "stop"

        return GenerationResult(
            text=accumulated,
            num_tokens=num_tokens,
            finish_reason=finish_reason,
            generation_tps=last_tps,
        )


class VLLMBackend:
    """Cloud GPU batched backend via `vllm` (lazy-imported).

    Always initializes `LLM(..., generation_config="vllm")` so Bilge's default
    `generation_config.json` (`repetition_penalty=1.1`) is never silently applied,
    and sends prompts as `prompt_token_ids` using the exact same BOS rule as MLXBackend.
    """

    supports_batch: bool = True

    def __init__(
        self,
        model_path: str,
        *,
        tensor_parallel_size: int = 1,
        max_model_len: int | None = None,
        dtype: str = "bfloat16",
        gpu_memory_utilization: float | None = None,
        generation_config: str = "vllm",
        lora_path: str | None = None,
        max_lora_rank: int = 32,
    ) -> None:
        from vllm import LLM

        kwargs: dict[str, Any] = {
            "model": model_path,
            "tensor_parallel_size": tensor_parallel_size,
            "dtype": dtype,
            "generation_config": generation_config,
        }
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        if gpu_memory_utilization is not None:
            kwargs["gpu_memory_utilization"] = gpu_memory_utilization
        self.lora_path = lora_path
        self._lora_request: Any = None
        if lora_path is not None:
            from vllm.lora.request import LoRARequest

            kwargs["enable_lora"] = True
            kwargs["max_lora_rank"] = int(max_lora_rank)
            self._lora_request = LoRARequest("bilgecot_adapter", 1, str(lora_path))
        self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()

    def _encode_prompt(self, prompt: str, *, add_bos: bool) -> list[int]:
        return encode_prompt_ids(self.tokenizer, prompt, add_bos=add_bos)

    def generate_batch(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        stop_sequences: list[str],
        seed: int,
        add_bos: bool,
        num_samples: int = 1,
    ) -> list[list[GenerationResult]]:
        from vllm import SamplingParams

        if not prompts:
            return []

        token_prompts = [
            {"prompt_token_ids": self._encode_prompt(p, add_bos=add_bos)}
            for p in prompts
        ]
        params = SamplingParams(
            n=int(num_samples),
            max_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            stop=stop_sequences or None,
            seed=int(seed),
        )
        if self._lora_request is not None:
            outputs = self.llm.generate(
                token_prompts, params, use_tqdm=True, lora_request=self._lora_request
            )
        else:
            outputs = self.llm.generate(token_prompts, params, use_tqdm=True)

        batch_results: list[list[GenerationResult]] = []
        for req_out in outputs:
            row_samples: list[GenerationResult] = []
            for comp in req_out.outputs:
                text, hit = truncate_on_stop(comp.text, stop_sequences)
                finish = "stop" if hit or comp.finish_reason == "stop" else "length"
                row_samples.append(
                    GenerationResult(
                        text=text,
                        num_tokens=len(comp.token_ids),
                        finish_reason=finish,
                    )
                )
            batch_results.append(row_samples)
        return batch_results

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        stop_sequences: list[str],
        seed: int,
        add_bos: bool,
    ) -> GenerationResult:
        return self.generate_batch(
            [prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
            seed=seed,
            add_bos=add_bos,
            num_samples=1,
        )[0][0]


def build_backend(backend_name: str, model_path: str, **kwargs: Any) -> GenerationBackend:
    name = backend_name.lower()
    if name == "mlx":
        return MLXBackend(model_path)
    if name == "vllm":
        return VLLMBackend(model_path, **kwargs)
    raise ValueError(f"Unsupported backend: {backend_name!r}")
