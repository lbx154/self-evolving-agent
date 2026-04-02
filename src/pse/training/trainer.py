from __future__ import annotations
import torch
from typing import Callable
from pse.config import TrainingConfig
from pse.experience.types import Experience
from pse.utils.logging import get_logger
from pse.utils.prompting import apply_chat_template_if_available
log = get_logger("trainer")

class LoRASFTTrainer:
    def __init__(self, model, tokenizer, config: TrainingConfig, disable_thinking: bool = False):
        self._model = model; self._tok = tokenizer; self._cfg = config; self._opt = None
        self._trainable_params = None
        self._disable_thinking = disable_thinking

    def _ensure_opt(self):
        if self._opt is None:
            self._trainable_params = [p for p in self._model.parameters() if p.requires_grad]
            self._opt = torch.optim.AdamW(
                [{"params": [p]} for p in self._trainable_params],
                lr=self._cfg.learning_rate,
            )
            log.info(
                "Optimizer initialized with %d trainable parameter groups",
                len(self._trainable_params),
            )

    def _prepare_inputs(self, exp: Experience) -> dict | None:
        prompt_prefix = apply_chat_template_if_available(
            self._tok,
            exp.prompt.rstrip(),
            disable_thinking=self._disable_thinking,
        )
        full_text = prompt_prefix + exp.chosen_response

        encoded = self._tok(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            padding=False,
        )
        prompt_only = self._tok(
            prompt_prefix,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            padding=False,
        )

        labels = encoded["input_ids"].clone()
        prompt_len = min(prompt_only["input_ids"].shape[1], labels.shape[1])
        if prompt_len >= labels.shape[1]:
            log.warning(
                "Skipping truncated sample with no response tokens left: trajectory_id=%s",
                exp.trajectory_id,
            )
            return None

        labels[:, :prompt_len] = -100
        encoded["labels"] = labels
        return {k: v.to(self._model.device) for k, v in encoded.items()}

    def train_on_experiences(self, batch: list[Experience], wait_fn: Callable | None = None) -> dict:
        self._ensure_opt(); self._model.train()
        total_loss = 0.0; optimizer_steps = 0; examples = 0
        grad_accum = max(1, self._cfg.micro_batch_size)
        self._opt.zero_grad(set_to_none=True)
        pending_grads = 0

        active_batch = batch[:self._cfg.max_steps_per_update]
        for idx, exp in enumerate(active_batch, 1):
            if wait_fn:
                wait_fn()

            inputs = self._prepare_inputs(exp)
            if inputs is None:
                continue

            out = self._model(**inputs)
            if out.loss is None:
                continue

            (out.loss / grad_accum).backward()
            total_loss += out.loss.item()
            examples += 1
            pending_grads += 1

            should_step = pending_grads == grad_accum or idx == len(active_batch)
            if should_step:
                torch.nn.utils.clip_grad_norm_(self._trainable_params, self._cfg.gradient_clip)
                self._opt.step()
                self._opt.zero_grad(set_to_none=True)
                optimizer_steps += 1
                pending_grads = 0

        if pending_grads:
            torch.nn.utils.clip_grad_norm_(self._trainable_params, self._cfg.gradient_clip)
            self._opt.step()
            self._opt.zero_grad(set_to_none=True)
            optimizer_steps += 1

        avg = total_loss / max(examples, 1)
        log.info(
            "Micro-update done: %d optimizer steps, %d examples, avg_loss=%.4f",
            optimizer_steps,
            examples,
            avg,
        )
        self._model.eval()
        return {
            "steps": optimizer_steps,
            "examples": examples,
            "avg_loss": avg,
            "total_steps": max(optimizer_steps, 1),
        }

    def get_lora_state_dict(self) -> dict:
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(self._model)
