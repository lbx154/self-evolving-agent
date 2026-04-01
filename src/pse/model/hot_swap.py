from __future__ import annotations
import copy
from pse.utils.logging import get_logger
log = get_logger("hot_swap")

class LoraHotSwapper:
    def __init__(self, model):
        self._model = model; self._staged = None; self.update_count = 0

    def snapshot(self) -> dict:
        from peft import get_peft_model_state_dict
        return copy.deepcopy(get_peft_model_state_dict(self._model))

    def rollback(self, snapshot: dict):
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self._model, snapshot); log.info("Rolled back LoRA weights")

    def stage_update(self, new_state: dict): self._staged = new_state

    def apply_if_ready(self) -> bool:
        if self._staged is None: return False
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self._model, self._staged)
        self.update_count += 1; self._staged = None
        log.info("Applied LoRA update #%d", self.update_count); return True
