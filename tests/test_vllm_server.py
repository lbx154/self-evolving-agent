from __future__ import annotations

import threading

from pse.config import EvolutionConfig
from pse.model.base import ModelManager
from pse.model.vllm_server import VLLMServerClient, _build_vllm_server_url, _normalize_vllm_server_base


def test_vllm_server_url_helpers_normalize_supported_bases():
    assert _normalize_vllm_server_base("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1"
    assert _normalize_vllm_server_base("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1"
    assert _normalize_vllm_server_base("http://127.0.0.1:8000/v1/completions") == "http://127.0.0.1:8000/v1"
    assert _build_vllm_server_url("http://127.0.0.1:8000", "load_lora_adapter") == "http://127.0.0.1:8000/v1/load_lora_adapter"


def test_vllm_server_client_load_and_generate_batch(monkeypatch):
    client = VLLMServerClient(
        api_base="http://127.0.0.1:8000",
        model_name="Qwen/Qwen3-8B",
        lora_name="active-steering",
        timeout=5,
        max_workers=2,
    )
    calls: list[tuple[str, dict]] = []
    lock = threading.Lock()

    def fake_post(url, payload):
        with lock:
            calls.append((url, dict(payload)))
        if url.endswith("/completions"):
            return {"choices": [{"text": f"rewritten::{payload['prompt']}"}]}
        return {"status": "ok"}

    monkeypatch.setattr(client, "_post", fake_post)

    client.load_lora_adapter("/tmp/adapter_v0001", base_model_name="Qwen/Qwen3-8B", load_inplace=True)
    outputs = client.generate_batch(["p1", "p2"], max_new_tokens=77)

    assert outputs == ["rewritten::p1", "rewritten::p2"]
    assert calls[0][0].endswith("/v1/load_lora_adapter")
    assert calls[0][1] == {
        "lora_name": "active-steering",
        "lora_path": "/tmp/adapter_v0001",
        "load_inplace": True,
        "base_model_name": "Qwen/Qwen3-8B",
    }
    completion_calls = calls[1:]
    assert len(completion_calls) == 2
    assert all(url.endswith("/v1/completions") for url, _ in completion_calls)
    assert {payload["prompt"] for _, payload in completion_calls} == {"p1", "p2"}
    assert {payload["max_tokens"] for _, payload in completion_calls} == {77}
    assert {payload["model"] for _, payload in completion_calls} == {"active-steering"}


class _DummyHotSwapper:
    def __init__(self):
        self._version = 0
        self._path = "/tmp/adapter_v0000"

    @property
    def active_version(self) -> int:
        return self._version

    @property
    def active_adapter_path(self) -> str:
        return self._path

    @property
    def lora_name(self) -> str:
        return "active-steering"


class _DummyServerEngine:
    def __init__(self):
        self.calls: list[tuple[str, str, bool]] = []

    def load_lora_adapter(self, adapter_path: str, *, base_model_name: str | None = None, load_inplace: bool = False) -> None:
        self.calls.append((adapter_path, base_model_name or "", load_inplace))

    def generate_batch(self, prompts, max_new_tokens=512, **kw):
        return [f"ok::{p}" for p in prompts]


def test_model_manager_vllm_server_syncs_only_on_new_versions():
    cfg = EvolutionConfig()
    cfg.model.name = "Qwen/Qwen3-8B"
    cfg.model.inference_backend = "vllm_server"

    mm = ModelManager(cfg)
    mm._hot_swapper = _DummyHotSwapper()
    mm._inference_engine = _DummyServerEngine()

    assert mm.sync_inference_adapter() is True
    assert mm._inference_engine.calls == [("/tmp/adapter_v0000", "Qwen/Qwen3-8B", False)]

    assert mm.sync_inference_adapter() is False
    assert mm._inference_engine.calls == [("/tmp/adapter_v0000", "Qwen/Qwen3-8B", False)]

    mm._hot_swapper._version = 1
    mm._hot_swapper._path = "/tmp/adapter_v0001"

    assert mm.generate_batch(["x"], max_new_tokens=8) == ["ok::x"]
    assert mm._inference_engine.calls[-1] == ("/tmp/adapter_v0001", "Qwen/Qwen3-8B", True)
