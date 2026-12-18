"""Prompt builders for base (5-shot Turkish) and thinking/SFT (zero-shot ChatML) models.

All 5 base few-shot examples are original Turkish problems, completely independent of
GSM8K-TR, MATH-500-TR, and yerli_tr_mini.
"""

from __future__ import annotations

from typing import Any

BASE_FEWSHOT_EXAMPLES: list[dict[str, str]] = [
    {
        "question": (
            "Bir kırtasiyede bir defter 24 TL, bir silgi 6 TL'dir. "
            "Burak 3 defter ve 4 silgi aldı. Toplam kaç TL ödedi?"
        ),
        "solution": (
            "3 defterin fiyatı: 3 * 24 = 72 TL.\n"
            "4 silginin fiyatı: 4 * 6 = 24 TL.\n"
            "Toplam tutar: 72 + 24 = 96 TL."
        ),
        "answer": "96",
    },
    {
        "question": (
            "Bir otoparkta sabah 58 araba vardı. Öğlene kadar 19 araba çıktı, "
            "sonra 14 araba daha girdi. Otoparkta kaç araba kaldı?"
        ),
        "solution": (
            "19 araba çıkınca kalan araba sayısı: 58 - 19 = 39.\n"
            "14 araba daha girince toplam araba sayısı: 39 + 14 = 53."
        ),
        "answer": "53",
    },
    {
        "question": (
            "Bir çiftlikte 120 litre süt üretildi. Sütün çeyreği peynir yapımına ayrıldı, "
            "kalan süt 5 litrelik bidonlara dolduruldu. Kaç bidon süt elde edildi?"
        ),
        "solution": (
            "Peynire ayrılan süt: 120 / 4 = 30 litre.\n"
            "Kalan süt: 120 - 30 = 90 litre.\n"
            "5 litrelik bidon sayısı: 90 / 5 = 18."
        ),
        "answer": "18",
    },
    {
        "question": (
            "Bir tren saatte 80 km hızla 2 saat, ardından saatte 60 km hızla "
            "3 saat yol aldı. Tren toplam kaç kilometre yol gitti?"
        ),
        "solution": (
            "İlk 2 saatte alınan yol: 80 * 2 = 160 km.\n"
            "Sonraki 3 saatte alınan yol: 60 * 3 = 180 km.\n"
            "Toplam yol: 160 + 180 = 340 km."
        ),
        "answer": "340",
    },
    {
        "question": (
            "Selin'in 420 TL'si vardı. Parasının %20'si ile bir çanta aldı, "
            "sonra 50 TL de yemek harcaması yaptı. Selin'in kaç TL'si kaldı?"
        ),
        "solution": (
            "Çantanın fiyatı: 420 * 20 / 100 = 84 TL.\n"
            "Toplam harcama: 84 + 50 = 134 TL.\n"
            "Kalan para: 420 - 134 = 286 TL."
        ),
        "answer": "286",
    },
]

# 4 original Turkish competition-style math examples (fraction, radical, algebraic, pi)
# completely independent of MATH-500-TR, GSM8K-TR, and yerli_tr_mini.
MATH_FEWSHOT_EXAMPLES: list[dict[str, str]] = [
    {
        "question": (
            "Bir torbada 3 kırmızı ve 5 mavi bilye vardır. Rastgele çekilen bir bilyenin "
            "kırmızı olma olasılığını en sade kesir olarak yazınız."
        ),
        "solution": (
            "Toplam bilye sayısı: 3 + 5 = 8.\n"
            "Kırmızı bilye sayısı: 3.\n"
            "Olasılık: \\frac{3}{8}."
        ),
        "answer": r"\frac{3}{8}",
    },
    {
        "question": (
            "Kenar uzunlukları 2 birim ve 4 birim olan bir dikdörtgenin köşegen uzunluğu kaç birimdir? "
            "Cevabınızı en sade köklü ifade olarak yazınız."
        ),
        "solution": (
            "Pisagor teoreminden d^2 = 2^2 + 4^2 = 4 + 16 = 20.\n"
            "Buradan d = \\sqrt{20} = 2\\sqrt{5}."
        ),
        "answer": r"2\sqrt{5}",
    },
    {
        "question": (
            "2(3x - 1) - (x + 4) cebirsel ifadesinin en sade halini bulunuz."
        ),
        "solution": (
            "Parantezleri açalım: 6x - 2 - x - 4.\n"
            "Benzer terimleri toplayalım: (6x - x) + (-2 - 4) = 5x - 6."
        ),
        "answer": "5x - 6",
    },
    {
        "question": (
            "Yarıçapı 3 birim olan bir dairenin alanını \\pi cinsinden bulunuz."
        ),
        "solution": (
            "Dairenin alanı A = \\pi r^2 formülü ile hesaplanır.\n"
            "r = 3 için A = \\pi \\cdot 3^2 = 9\\pi."
        ),
        "answer": r"9\pi",
    },
]

DEFAULT_BASE_STOP_SEQUENCES: list[str] = ["\nSoru:", "\n\nSoru:", "<|im_end|>"]
DEFAULT_DIRECT_STOP_SEQUENCES: list[str] = ["\n"]
DEFAULT_CHAT_STOP_SEQUENCES: list[str] = ["<|im_end|>"]
CHAT_THINK_ANSWER_SUFFIX: str = "Son satıra yalnızca 'Cevap: ' yaz ve ardından sonucu ekle."


def build_base_fewshot_prompt(
    question: str,
    *,
    examples: list[dict[str, str]] | None = None,
) -> str:
    """Format a 5-shot Turkish math prompt for a pretrained base model."""
    shots = examples if examples is not None else BASE_FEWSHOT_EXAMPLES
    parts: list[str] = [
        "Aşağıdaki matematik problemlerini adım adım çöz ve en sonda 'Cevap: <sayı>' biçiminde sonucu yaz."
    ]
    for ex in shots:
        parts.append(
            f"Soru: {ex['question']}\n"
            f"Çözüm: {ex['solution']}\n"
            f"Cevap: {ex['answer']}"
        )
    parts.append(f"Soru: {question.strip()}\nÇözüm:")
    return "\n\n".join(parts)


def build_direct_answer_prompt(
    question: str,
    *,
    examples: list[dict[str, str]] | None = None,
) -> str:
    """Format a 5-shot direct-answer prompt (no solution steps) for the 'easy without thinking' filter."""
    shots = examples if examples is not None else BASE_FEWSHOT_EXAMPLES
    parts: list[str] = ["Soruları çözüm yazmadan yalnızca cevapla."]
    for ex in shots:
        parts.append(
            f"Soru: {ex['question']}\n"
            f"Cevap: {ex['answer']}"
        )
    parts.append(f"Soru: {question.strip()}\nCevap:")
    return "\n\n".join(parts)


def build_math_fewshot_prompt(
    question: str,
    *,
    examples: list[dict[str, str]] | None = None,
) -> str:
    """Format a 4-shot Turkish symbolic/fraction math prompt for MATH-500-TR."""
    shots = examples if examples is not None else MATH_FEWSHOT_EXAMPLES
    parts: list[str] = [
        "Aşağıdaki matematik sorularını adım adım çöz ve en sonda tam değeri "
        "(kesir, köklü ifade veya cebirsel ifade olarak) 'Cevap: <ifade>' biçiminde yaz."
    ]
    for ex in shots:
        parts.append(
            f"Soru: {ex['question']}\n"
            f"Çözüm: {ex['solution']}\n"
            f"Cevap: {ex['answer']}"
        )
    parts.append(f"Soru: {question.strip()}\nÇözüm:")
    return "\n\n".join(parts)


def build_chat_think_prompt(
    question: str,
    *,
    system_prompt: str | None = None,
    enable_thinking: bool = True,
    chat_template: str | None = None,
    tokenizer: Any | None = None,
) -> str:
    """Format a zero-shot ChatML prompt for a thinking / SFT model.

    When `chat_template == "model"`, uses `tokenizer.apply_chat_template(...)`
    with `add_generation_prompt=True` and `enable_thinking=enable_thinking`,
    appending the Turkish answer-format instruction to the user message.
    """
    if chat_template == "model":
        if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
            raise ValueError(
                "chat_template='model' requires a tokenizer with apply_chat_template()."
            )
        user_content = f"{question.strip()}\n\n{CHAT_THINK_ANSWER_SUFFIX}"
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": user_content})
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )

    blocks: list[str] = []
    if system_prompt:
        blocks.append(f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n")
    blocks.append(f"<|im_start|>user\n{question.strip()}<|im_end|>\n")
    if enable_thinking:
        blocks.append("<|im_start|>assistant\n<think>\n")
    else:
        blocks.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(blocks)


def build_prompt(
    question: str,
    *,
    mode: str = "base_fewshot",
    system_prompt: str | None = None,
    enable_thinking: bool = True,
    examples: list[dict[str, str]] | None = None,
    chat_template: str | None = None,
    tokenizer: Any | None = None,
) -> str:
    """Build a prompt according to protocol mode (`base_fewshot`, `direct_answer`, `math_fewshot`, or `chat_think`)."""
    if mode == "base_fewshot":
        return build_base_fewshot_prompt(question, examples=examples)
    if mode == "direct_answer":
        return build_direct_answer_prompt(question, examples=examples)
    if mode == "math_fewshot":
        return build_math_fewshot_prompt(question, examples=examples)
    if mode == "chat_think":
        return build_chat_think_prompt(
            question,
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
            chat_template=chat_template,
            tokenizer=tokenizer,
        )
    raise ValueError(f"Unsupported prompt mode: {mode!r}")


def default_stop_sequences(mode: str) -> list[str]:
    if mode == "direct_answer":
        return list(DEFAULT_DIRECT_STOP_SEQUENCES)
    if mode in {"base_fewshot", "math_fewshot"}:
        return list(DEFAULT_BASE_STOP_SEQUENCES)
    if mode == "chat_think":
        return list(DEFAULT_CHAT_STOP_SEQUENCES)
    return ["<|im_end|>"]


def prompt_metadata(mode: str) -> dict[str, Any]:
    if mode in {"base_fewshot", "direct_answer"}:
        shots = len(BASE_FEWSHOT_EXAMPLES)
    elif mode == "math_fewshot":
        shots = len(MATH_FEWSHOT_EXAMPLES)
    else:
        shots = 0
    return {
        "mode": mode,
        "num_shots": shots,
        "stop_sequences": default_stop_sequences(mode),
    }
