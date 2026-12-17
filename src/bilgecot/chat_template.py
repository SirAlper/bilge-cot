"""ChatML + <think> Jinja template, multi-turn history stripping, and assistant-only loss masking.

Fixed whitespace contract (critical for plain_text BPE stability on Bilge-9B):
- Thinking open delimiter : "<think>\\n"     -> tokens [283, 54603, 1580]
- Thinking close delimiter: "\\n</think>\\n\\n" (text fixed; leading "\\n" may merge with preceding
                            punctuation in BPE, while "</think>\\n\\n" is invariant -> [1955, 54603, 8141])
- No-think empty block    : "<think>\\n\\n</think>\\n\\n"
- Multi-turn rule         : Earlier assistant messages have <think>...</think> stripped;
                            only the final assistant message (when after the last user turn)
                            retains its thinking block.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import jinja2
import yaml

# Shared Jinja2 template compatible with both Hugging Face `apply_chat_template` and `render_chat`.
CHATML_THINK_JINJA_TEMPLATE: str = (
    "{%- set ns = namespace(last_user_idx=-1, last_asst_idx=-1, eff_think=(enable_thinking if enable_thinking is defined else true)) -%}\n"
    "{%- for m in messages -%}\n"
    "  {%- if m['role'] == 'user' -%}\n"
    "    {%- set ns.last_user_idx = loop.index0 -%}\n"
    "  {%- elif m['role'] == 'assistant' -%}\n"
    "    {%- set ns.last_asst_idx = loop.index0 -%}\n"
    "  {%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- if ns.last_user_idx >= 0 -%}\n"
    "  {%- set last_u = messages[ns.last_user_idx]['content'] or '' -%}\n"
    "  {%- if '/no_think' in last_u -%}\n"
    "    {%- set ns.eff_think = false -%}\n"
    "  {%- elif '/think' in last_u -%}\n"
    "    {%- set ns.eff_think = true -%}\n"
    "  {%- endif -%}\n"
    "{%- endif -%}\n"
    "{%- for m in messages -%}\n"
    "  {%- if m['role'] == 'assistant' -%}\n"
    "    {{- '<|im_start|>assistant\\n' -}}\n"
    "    {%- set is_final_asst = (not add_generation_prompt) and (loop.index0 == ns.last_asst_idx) and (loop.index0 > ns.last_user_idx) -%}\n"
    "    {%- set raw_content = m['content'] or '' -%}\n"
    "    {%- set has_rc = (m.reasoning_content is defined and m.reasoning_content) -%}\n"
    "    {%- set clean_content = (raw_content.split('</think>', 1)[1] if '</think>' in raw_content else raw_content).lstrip('\\n') -%}\n"
    "    {%- if is_final_asst -%}\n"
    "      {%- if has_rc and ns.eff_think -%}\n"
    "        {{- '<think>\\n' + m.reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + clean_content -}}\n"
    "      {%- elif ('<think>' in raw_content and '</think>' in raw_content) and ns.eff_think -%}\n"
    "        {%- set inner_think = raw_content.split('<think>', 1)[1].split('</think>', 1)[0].strip('\\n') -%}\n"
    "        {{- '<think>\\n' + inner_think + '\\n</think>\\n\\n' + clean_content -}}\n"
    "      {%- else -%}\n"
    "        {{- '<think>\\n\\n</think>\\n\\n' + clean_content -}}\n"
    "      {%- endif -%}\n"
    "    {%- else -%}\n"
    "      {{- clean_content -}}\n"
    "    {%- endif -%}\n"
    "    {{- '<|im_end|>\\n' -}}\n"
    "  {%- else -%}\n"
    "    {{- '<|im_start|>' + m['role'] + '\\n' + (m['content'] or '') + '<|im_end|>\\n' -}}\n"
    "  {%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "  {%- if ns.eff_think -%}\n"
    "    {{- '<|im_start|>assistant\\n<think>\\n' -}}\n"
    "  {%- else -%}\n"
    "    {{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' -}}\n"
    "  {%- endif -%}\n"
    "{%- endif -%}"
)

_JINJA_ENV = jinja2.Environment(autoescape=False, keep_trailing_newline=True)
_COMPILED_TEMPLATE = _JINJA_ENV.from_string(CHATML_THINK_JINJA_TEMPLATE)

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", flags=re.DOTALL)


def load_template_config(config_path: str | Path = "configs/template.yaml") -> dict[str, Any]:
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}")
    return data


def get_jinja_template() -> str:
    """Return the canonical ChatML + <think> Jinja2 template string."""
    return CHATML_THINK_JINJA_TEMPLATE


def strip_think_block(text: str) -> str:
    """Remove any <think>...</think> block and leading blank lines after it."""
    if not text:
        return ""
    if "</think>" in text:
        return text.split("</think>", 1)[1].lstrip("\n")
    return _THINK_BLOCK_RE.sub("", text).lstrip("\n")


def render_chat(
    messages: list[dict[str, Any]],
    *,
    enable_thinking: bool = True,
    add_generation_prompt: bool = False,
) -> str:
    """Render ChatML messages using the exact same Jinja template exported to tokenizer_config.json."""
    return _COMPILED_TEMPLATE.render(
        messages=messages,
        enable_thinking=enable_thinking,
        add_generation_prompt=add_generation_prompt,
    )


def _find_subsequence_positions(seq: list[int], sub: list[int]) -> list[int]:
    if not sub or len(sub) > len(seq):
        return []
    positions: list[int] = []
    end = len(seq) - len(sub) + 1
    for i in range(end):
        if seq[i : i + len(sub)] == sub:
            positions.append(i)
    return positions


def _resolve_train_on(
    train_on: str | None,
    template_config_path: str | Path = "configs/template.yaml",
) -> str:
    if train_on is None:
        cfg_path = Path(template_config_path)
        if cfg_path.is_file():
            cfg = load_template_config(cfg_path)
            train_on = str(cfg.get("train_on", "last"))
        else:
            train_on = "last"
    if train_on not in {"last", "all"}:
        raise ValueError(f"Unsupported train_on value: {train_on!r} (expected 'last' or 'all')")
    return train_on


def tokenize_and_mask(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    enable_thinking: bool = True,
    max_length: int | None = None,
    train_on: str | None = None,
    template_config_path: str | Path = "configs/template.yaml",
) -> dict[str, list[int]]:
    """Tokenize rendered ChatML conversation with `add_special_tokens=False` and assistant-only loss mask.

    - Never double-prepends BOS (`<|im_start|>=0` appears once at index 0).
    - Masks `system`, `user`, `<|im_start|>assistant\\n` header, and trailing `\\n` with `-100`.
    - `train_on="last"` (default, from `configs/template.yaml`): unmasks ONLY the final assistant
      body + `<|im_end|>` (id 1).
    - `train_on="all"`: unmasks every assistant turn's body + `<|im_end|>` (id 1).
    """
    resolved_train_on = _resolve_train_on(train_on, template_config_path=template_config_path)
    rendered = render_chat(
        messages,
        enable_thinking=enable_thinking,
        add_generation_prompt=False,
    )
    input_ids = list(tokenizer.encode(rendered, add_special_tokens=False))
    labels = [-100] * len(input_ids)

    asst_header_ids = list(tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False))
    eos_id = int(getattr(tokenizer, "eos_token_id", 1))

    # Locate `<|im_start|>assistant\n` spans and unmask according to train_on ("last" vs "all")
    header_starts = _find_subsequence_positions(input_ids, asst_header_ids)
    target_starts = header_starts[-1:] if resolved_train_on == "last" else header_starts
    for h_start in target_starts:
        body_start = h_start + len(asst_header_ids)
        pos = body_start
        while pos < len(input_ids):
            labels[pos] = input_ids[pos]
            if input_ids[pos] == eos_id:
                break
            pos += 1

    if max_length is not None and len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
    }
