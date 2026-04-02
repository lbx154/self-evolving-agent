from __future__ import annotations

import torch
from torch.utils.data import Dataset

from pse.experience.types import Experience
from pse.utils.prompting import apply_chat_template_if_available


class ExperienceDataset(Dataset):
    def __init__(self, experiences: list[Experience], tokenizer, max_length: int = 2048):
        self._items = experiences
        self._tok = tokenizer
        self._max_length = max_length

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        exp = self._items[idx]
        prompt_prefix = apply_chat_template_if_available(self._tok, exp.prompt.rstrip())
        full_text = prompt_prefix + exp.chosen_response
        encoded = self._tok(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_length,
            padding=False,
        )
        prompt_only = self._tok(
            prompt_prefix,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_length,
            padding=False,
        )
        labels = encoded["input_ids"].clone()
        prompt_len = min(prompt_only["input_ids"].shape[1], labels.shape[1])
        labels[:, :prompt_len] = -100
        encoded["labels"] = labels
        return {k: v.squeeze(0) for k, v in encoded.items()}
