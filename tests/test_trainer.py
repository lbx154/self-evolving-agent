from __future__ import annotations

import torch

from pse.config import TrainingConfig
from pse.experience.types import Experience
from pse.training.trainer import LoRASFTTrainer


class FakeTokenizer:
    def __init__(self):
        self._vocab: dict[str, int] = {}

    def _encode(self, text: str) -> list[int]:
        ids = []
        for token in text.split():
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab) + 1
            ids.append(self._vocab[token])
        return ids or [0]

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=2048, padding=False):
        if isinstance(text, list):
            encoded = [self._encode(t)[:max_length] for t in text]
            width = max(len(ids) for ids in encoded)
            padded = [ids + [0] * (width - len(ids)) for ids in encoded]
            mask = [[1] * len(ids) + [0] * (width - len(ids)) for ids in encoded]
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }

        ids = self._encode(text)[:max_length]
        tensor = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}


class FakeOutput:
    def __init__(self, loss: torch.Tensor):
        self.loss = loss


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.last_labels: list[torch.Tensor] = []

    @property
    def device(self):
        return self.scale.device

    def forward(self, input_ids, attention_mask=None, labels=None):
        assert labels is not None
        self.last_labels.append(labels.detach().clone())
        active = (labels != -100).float().sum()
        loss = self.scale * active
        return FakeOutput(loss)


def test_trainer_masks_prompt_tokens():
    trainer = LoRASFTTrainer(FakeModel(), FakeTokenizer(), TrainingConfig())
    exp = Experience(trajectory_id="t1", prompt="rewrite prompt", chosen_response="better answer")

    stats = trainer.train_on_experiences([exp])

    assert stats["examples"] == 1
    labels = trainer._model.last_labels[-1].squeeze(0).tolist()
    assert labels[:2] == [-100, -100]
    assert labels[2:] != [-100, -100]


def test_trainer_uses_micro_batch_size_for_gradient_accumulation():
    cfg = TrainingConfig(micro_batch_size=2, max_steps_per_update=8)
    trainer = LoRASFTTrainer(FakeModel(), FakeTokenizer(), cfg)
    batch = [
        Experience(trajectory_id=f"t{i}", prompt=f"task {i}", chosen_response=f"answer {i}")
        for i in range(3)
    ]

    stats = trainer.train_on_experiences(batch)

    assert stats["examples"] == 3
    assert stats["steps"] == 2
