from __future__ import annotations
import copy
import threading
from pathlib import Path
from pse.utils.logging import get_logger
log = get_logger("hot_swap")

class LoraHotSwapper:
    def __init__(self, model, publish_dir: str | Path, base_model_name: str, lora_name: str = "active-steering"):
        self._model = model; self._staged = None; self.update_count = 0
        self._lock = threading.Lock()
        self._publish_root = Path(publish_dir)
        self._publish_root.mkdir(parents=True, exist_ok=True)
        self._base_model_name = base_model_name
        self._lora_name = lora_name
        self._active_version = 0
        self._active_path = self._version_path(self._active_version)
        self._needs_vllm_reload = True
        self._publish_current()

    def _version_path(self, version: int) -> Path:
        return self._publish_root / f"adapter_v{version:04d}"

    def _publish_current(self):
        self._active_path.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(self._active_path))
        log.info("Published LoRA adapter version %d to %s", self._active_version, self._active_path)

    def snapshot(self) -> dict:
        from peft import get_peft_model_state_dict
        with self._lock:
            return copy.deepcopy(get_peft_model_state_dict(self._model))

    def rollback(self, snapshot: dict):
        from peft import set_peft_model_state_dict
        with self._lock:
            set_peft_model_state_dict(self._model, snapshot)
            self._staged = None
        log.info("Rolled back LoRA weights")

    def stage_update(self, new_state: dict):
        with self._lock:
            self._staged = copy.deepcopy(new_state)

    def apply_if_ready(self) -> bool:
        with self._lock:
            if self._staged is None:
                return False
            staged = self._staged
            self._staged = None
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self._model, staged)
        with self._lock:
            self.update_count += 1
            self._active_version += 1
            self._active_path = self._version_path(self._active_version)
            self._needs_vllm_reload = True
            self._publish_current()
            version = self._active_version
        log.info("Applied LoRA update #%d", version); return True

    def build_vllm_request(self):
        from vllm.lora.request import LoRARequest
        with self._lock:
            req = LoRARequest(
                lora_name=self._lora_name,
                lora_int_id=1,
                lora_path=str(self._active_path),
                base_model_name=self._base_model_name,
                load_inplace=self._needs_vllm_reload,
            )
            self._needs_vllm_reload = False
            return req

    @property
    def active_adapter_path(self) -> str:
        with self._lock:
            return str(self._active_path)

    @property
    def active_version(self) -> int:
        with self._lock:
            return self._active_version

    @property
    def lora_name(self) -> str:
        with self._lock:
            return self._lora_name
