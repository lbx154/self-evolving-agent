from __future__ import annotations

from pathlib import Path

import peft

from pse.model.hot_swap import LoraHotSwapper


class FakeModel:
    def __init__(self):
        self.state = {"value": 0}

    def save_pretrained(self, path: str):
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapter.txt").write_text(str(self.state["value"]))


def test_hot_swapper_publishes_versioned_adapters(monkeypatch, tmp_path):
    def fake_get_state_dict(model):
        return dict(model.state)

    def fake_set_state_dict(model, state):
        model.state = dict(state)

    monkeypatch.setattr(peft, "get_peft_model_state_dict", fake_get_state_dict)
    monkeypatch.setattr(peft, "set_peft_model_state_dict", fake_set_state_dict)

    model = FakeModel()
    swapper = LoraHotSwapper(model, tmp_path / "adapters", "Qwen/Qwen3-8B")

    assert (tmp_path / "adapters" / "adapter_v0000" / "adapter.txt").read_text() == "0"

    first = swapper.build_vllm_request()
    second = swapper.build_vllm_request()
    assert first.load_inplace is True
    assert second.load_inplace is False

    swapper.stage_update({"value": 7})
    assert swapper.apply_if_ready() is True
    assert swapper.active_version == 1
    assert swapper.active_adapter_path.endswith("adapter_v0001")
    assert (tmp_path / "adapters" / "adapter_v0001" / "adapter.txt").read_text() == "7"

    reloaded = swapper.build_vllm_request()
    assert reloaded.load_inplace is True
    assert reloaded.path.endswith("adapter_v0001")
