from __future__ import annotations

import re


def apply_chat_template_if_available(tokenizer, prompt: str, disable_thinking: bool = False) -> str:
    if not prompt:
        return prompt
    stripped = prompt.lstrip()
    if stripped.startswith("<|im_start|>"):
        return prompt
    if disable_thinking and not stripped.startswith("/no_think"):
        prompt = "/no_think\n" + prompt
    if not getattr(tokenizer, "chat_template", None):
        return prompt
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def strip_model_markup(text: str) -> str:
    if not text:
        return text
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = cleaned.replace("<|im_end|>", "")
    return cleaned.strip()
