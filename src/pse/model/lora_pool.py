from __future__ import annotations
from pathlib import Path
from pse.utils.logging import get_logger
log = get_logger("lora_pool")

class LoraAdapterPool:
    def __init__(self, model, lora_config):
        self._model = model
        self._adapters: dict[str, str | None] = {"default": None}
        self._active = "default"

    def list_adapters(self) -> list[str]:
        return list(self._adapters.keys())

    def create_adapter(self, name: str, path: str | Path | None = None):
        self._adapters[name] = str(path) if path is not None else None
        log.info("Registered adapter '%s'", name)

    def activate_adapter(self, name: str):
        if name not in self._adapters:
            raise KeyError(f"Unknown adapter: {name}")
        if hasattr(self._model, "set_adapter"):
            self._model.set_adapter(name)
        self._active = name
        log.info("Activated adapter '%s'", name)

    def save_adapter(self, name: str, path: str | Path):
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(p))
        self._adapters[name] = str(p)
        log.info("Saved adapter '%s' to %s", name, p)

    def load_adapter(self, name: str, path: str | Path):
        p = Path(path)
        if hasattr(self._model, "load_adapter"):
            self._model.load_adapter(str(p), adapter_name=name)
        self._adapters[name] = str(p)
        log.info("Loaded adapter '%s' from %s", name, p)

    def delete_adapter(self, name: str):
        if name == "default":
            raise ValueError("Refusing to delete default adapter")
        if hasattr(self._model, "delete_adapter"):
            self._model.delete_adapter(name)
        self._adapters.pop(name, None)
        if self._active == name:
            self._active = "default"
        log.info("Deleted adapter '%s'", name)

    @property
    def active_adapter(self) -> str:
        return self._active
