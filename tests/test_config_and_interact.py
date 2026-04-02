from __future__ import annotations

from pathlib import Path

from pse.config import EvolutionConfig
from pse.evolution.loop import EvolutionLoop
def test_from_yaml_loads_legacy_default_config():
    cfg = EvolutionConfig.from_yaml(Path("configs/default.yaml"))
    assert cfg.model.name == "Qwen/Qwen3-8B"
    assert cfg.model.dtype == "bfloat16"
    assert cfg.lora.rank == 16
    assert cfg.lora.alpha == 32
    assert cfg.training.max_steps_per_update == 50
    assert cfg.training.gradient_clip == 1.0
    assert cfg.model.adapter_dir == "./adapter_checkpoints"


class _DummyJudge:
    def __init__(self, *args, **kwargs):
        return None

    def filter_quality(self, trajectories):
        for t in trajectories:
            t.judge_score = 0.9
            t.is_success = True
            t.feedback = "ok"
        return trajectories


class _DummyModelManager:
    def __init__(self, config):
        self.config = config

    def load_model(self):
        return None

    def get_model(self):
        return object()

    def get_tokenizer(self):
        return object()

    @property
    def hot_swapper(self):
        return None

    @property
    def inference_backend(self):
        return "hf"

    def generate(self, prompt: str, max_new_tokens: int = 128, **kw):
        return f"answer::{prompt}"

    def sync_inference_adapter(self, force: bool = False):
        return False


class _DummyPool:
    def __init__(self, model, lora_config):
        self._model = model

    def list_adapters(self):
        return ["default"]

    def save_adapter(self, name, path):
        return None


class _DummyAsyncLoop:
    def __init__(self, model_manager, collector, replay_buffer, config, self_judge=None):
        self._running = False

    def start(self):
        self._running = True

    def stop(self):
        self._running = False

    def get_stats(self):
        return {"running": self._running}


def test_evolution_loop_interact_records_pending_trajectory(monkeypatch):
    monkeypatch.setattr("pse.evolution.loop.ModelManager", _DummyModelManager)
    monkeypatch.setattr("pse.evolution.loop.LoraAdapterPool", _DummyPool)
    monkeypatch.setattr("pse.evolution.loop.AsyncTrainingLoop", _DummyAsyncLoop)
    monkeypatch.setattr("pse.evolution.loop.SelfJudge", _DummyJudge)

    evo = EvolutionLoop(EvolutionConfig())
    evo.initialize()

    out = evo.interact("2 + 2 = ?", max_new_tokens=16)
    pending = evo.collector.get_pending()

    assert out == "answer::2 + 2 = ?"
    assert len(pending) == 1
    assert pending[0].judge_score is None
    assert pending[0].is_success is False
    assert pending[0].response == "answer::2 + 2 = ?"
