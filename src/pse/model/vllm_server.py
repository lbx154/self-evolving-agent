from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Any

import requests

from pse.utils.logging import get_logger

log = get_logger("vllm_server")


def _normalize_vllm_server_base(api_base: str) -> str:
    base = api_base.rstrip("/")
    for suffix in ("/completions", "/models", "/load_lora_adapter", "/unload_lora_adapter"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    if base.endswith("/v1"):
        return base
    return f"{base}/v1"


def _build_vllm_server_url(api_base: str, endpoint: str) -> str:
    return f"{_normalize_vllm_server_base(api_base)}/{endpoint.lstrip('/')}"


class VLLMServerClient:
    def __init__(
        self,
        api_base: str,
        model_name: str,
        lora_name: str,
        api_key: str = "",
        timeout: int = 120,
        max_workers: int = 16,
    ):
        self.api_base = _normalize_vllm_server_base(api_base)
        self.model_name = model_name
        self.lora_name = lora_name
        self.api_key = api_key
        self.timeout = timeout
        self.max_workers = max(1, max_workers)
        self._tls = threading.local()
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="vllm-http")
        self._completions_url = _build_vllm_server_url(self.api_base, "completions")
        self._load_lora_url = _build_vllm_server_url(self.api_base, "load_lora_adapter")
        self._unload_lora_url = _build_vllm_server_url(self.api_base, "unload_lora_adapter")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            self._tls.session = sess
        return sess

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._session().post(url, headers=self._headers(), json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"Unexpected vLLM server response: {type(data).__name__}")
        return data

    def load_lora_adapter(self, lora_path: str, *, base_model_name: str | None = None, load_inplace: bool = False) -> None:
        payload: dict[str, Any] = {
            "lora_name": self.lora_name,
            "lora_path": lora_path,
            "load_inplace": load_inplace,
        }
        if base_model_name:
            payload["base_model_name"] = base_model_name
        self._post(self._load_lora_url, payload)
        log.info("Loaded vLLM server adapter '%s' from %s (load_inplace=%s)", self.lora_name, lora_path, load_inplace)

    def unload_lora_adapter(self) -> None:
        self._post(self._unload_lora_url, {"lora_name": self.lora_name})
        log.info("Unloaded vLLM server adapter '%s'", self.lora_name)

    def _generate_one(self, prompt: str, *, max_new_tokens: int, temperature: float, **kw) -> str:
        payload = {
            "model": self.lora_name,
            "prompt": prompt,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        payload.update(kw)
        data = self._post(self._completions_url, payload)
        choices = data.get("choices", [])
        if choices and isinstance(choices, list):
            first = choices[0]
            if isinstance(first, dict) and "text" in first:
                return first["text"]
        return ""

    def generate(self, prompt: str, max_new_tokens: int = 512, **kw) -> str:
        temperature = kw.pop("temperature", 0.0)
        kw.pop("do_sample", None)
        return self._generate_one(prompt, max_new_tokens=max_new_tokens, temperature=temperature, **kw)

    def generate_batch(self, prompts: list[str], max_new_tokens: int = 512, **kw) -> list[str]:
        if not prompts:
            return []
        if len(prompts) == 1:
            return [self.generate(prompts[0], max_new_tokens=max_new_tokens, **kw)]

        temperature = kw.pop("temperature", 0.0)
        kw.pop("do_sample", None)
        futures = [
            self._pool.submit(
                self._generate_one,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                **dict(kw),
            )
            for prompt in prompts
        ]
        return [future.result() for future in futures]

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
