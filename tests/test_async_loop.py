from __future__ import annotations

from pse.config import EvolutionConfig
from pse.experience.types import Trajectory
from pse.training.async_loop import AsyncTrainingLoop


class DummyCollector:
    def __init__(self):
        self.pending = [Trajectory(prompt="task", response="rewrite", judge_score=1.0, is_success=True)]

    def get_pending(self):
        return list(self.pending)

    def mark_processed(self, ids):
        self.pending = [t for t in self.pending if t.id not in ids]

    def pending_count(self):
        return len(self.pending)


class DummyReplayBuffer:
    def __init__(self):
        self.items = []

    def add(self, item):
        self.items.append(item)

    def sample(self, n):
        return []

    def size(self):
        return len(self.items)


class DummyHotSwapper:
    def __init__(self):
        self.staged = None
        self.applied = 0

    def snapshot(self):
        return {"version": 0}

    def rollback(self, snapshot):
        raise AssertionError("rollback should not be triggered in this test")

    def stage_update(self, state):
        self.staged = state

    def apply_if_ready(self):
        self.applied += 1
        return True


class DummyModelManager:
    def __init__(self):
        self.hot_swapper = DummyHotSwapper()
        self.sync_calls = 0

    def get_model(self):
        return object()

    def get_tokenizer(self):
        return object()

    def wait_inference_idle(self, timeout=5.0):
        return True

    def sync_inference_adapter(self, force: bool = False):
        self.sync_calls += 1
        return True


class DummyTrainer:
    def __init__(self, model, tokenizer, config):
        self.state = {"weights": 1}

    def train_on_experiences(self, batch, wait_fn=None):
        return {"steps": 1, "avg_loss": 0.25, "examples": len(batch)}

    def get_lora_state_dict(self):
        return dict(self.state)


def test_async_loop_applies_hot_swap(monkeypatch):
    monkeypatch.setattr("pse.training.async_loop.LoRASFTTrainer", DummyTrainer)

    config = EvolutionConfig()
    config.rollback_on_regression = False
    config.training.replay_mix_ratio = 0.0

    model_manager = DummyModelManager()
    collector = DummyCollector()
    replay = DummyReplayBuffer()
    loop = AsyncTrainingLoop(model_manager, collector, replay, config)
    loop._trainer = DummyTrainer(None, None, config.training)

    loop._cycle()

    assert replay.size() == 1
    assert model_manager.hot_swapper.staged == {"weights": 1}
    assert model_manager.hot_swapper.applied == 1
    assert model_manager.sync_calls == 1
    assert loop.get_stats()["updates"] == 1
