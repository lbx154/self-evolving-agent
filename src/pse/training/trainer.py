from __future__ import annotations
import torch
from typing import Callable
from pse.config import TrainingConfig
from pse.experience.types import Experience
from pse.utils.logging import get_logger
log = get_logger("trainer")

class LoRASFTTrainer:
    def __init__(self, model, tokenizer, config: TrainingConfig):
        self._model = model; self._tok = tokenizer; self._cfg = config; self._opt = None

    def _ensure_opt(self):
        if self._opt is None:
            ps = [p for p in self._model.parameters() if p.requires_grad]
            self._opt = torch.optim.AdamW([{"params": [p]} for p in ps], lr=self._cfg.learning_rate)
            log.info("Optimizer initialized with %d trainable parameter groups", len(ps))

    def train_on_experiences(self, batch: list[Experience], wait_fn: Callable | None = None) -> dict:
        self._ensure_opt(); self._model.train()
        total_loss = 0.0; steps = 0
        for exp in batch[:self._cfg.max_steps_per_update]:
            if wait_fn: wait_fn()
            text = exp.prompt + "\n" + exp.chosen_response
            inputs = self._tok(text, return_tensors="pt", truncation=True, max_length=2048, padding=False)
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
            inputs["labels"] = inputs["input_ids"].clone()
            out = self._model(**inputs)
            if out.loss is None: continue
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), self._cfg.gradient_clip)
            self._opt.step(); self._opt.zero_grad()
            total_loss += out.loss.item(); steps += 1
        avg = total_loss / max(steps, 1)
        log.info("Micro-update done: %d steps, avg_loss=%.4f", steps, avg)
        self._model.eval()
        return {"steps": steps, "avg_loss": avg, "total_steps": max(steps, 1)}

    def get_lora_state_dict(self) -> dict:
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(self._model)
