from __future__ import annotations
from pathlib import Path
from pse.utils.logging import get_logger
log = get_logger("lora_pool")

class LoraAdapterPool:
    def __init__(self, model, lora_config):
        self._model = model; self._adapters = {"default": True}
    def list_adapters(self) -> list[str]: return list(self._adapters.keys())
    def save_adapter(self, name: str, path: str | Path):
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(p)); log.info("Saved adapter '%s' to %s", name, p)
