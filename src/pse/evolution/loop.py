from __future__ import annotations
from pathlib import Path
from pse.config import EvolutionConfig
from pse.experience.collector import ExperienceCollector
from pse.experience.replay_buffer import ReplayBuffer
from pse.experience.self_judge import SelfJudge
from pse.experience.types import Experience, Trajectory
from pse.model.base import ModelManager
from pse.model.lora_pool import LoraAdapterPool
from pse.training.async_loop import AsyncTrainingLoop
from pse.training.trainer import LoRASFTTrainer
from pse.utils.logging import get_logger
log = get_logger("evolution")

class EvolutionLoop:
    def __init__(self, config: EvolutionConfig):
        self.config = config; self.model_manager = ModelManager(config)
        self.collector = ExperienceCollector()
        self.replay_buffer = ReplayBuffer(max_size=config.replay_buffer.max_size, priority_alpha=config.replay_buffer.priority_alpha)
        self._pool: LoraAdapterPool | None = None; self._async: AsyncTrainingLoop | None = None
        self._judge: SelfJudge | None = None

    def initialize(self):
        log.info("Initializing EvolutionLoop..."); self.model_manager.load_model()
        self._pool = LoraAdapterPool(self.model_manager.get_model(), self.config.lora)
        self._judge = SelfJudge(
            self.model_manager,
            score_threshold=self.config.self_judge.score_threshold,
            max_tokens=self.config.self_judge.max_judge_tokens,
        )
        self._async = AsyncTrainingLoop(
            model_manager=self.model_manager,
            collector=self.collector,
            replay_buffer=self.replay_buffer,
            config=self.config,
            self_judge=self._judge,
        )
        log.info("EvolutionLoop initialized")

    def start_evolution(self):
        if self._async is None: raise RuntimeError("Call initialize() first")
        self._async.start()

    def stop_evolution(self):
        if self._async: self._async.stop()

    def interact(self, task: str, max_new_tokens: int = 128) -> str:
        if self._judge is None:
            raise RuntimeError("Call initialize() first")
        response = self.model_manager.generate(task, max_new_tokens=max_new_tokens, temperature=0.7)
        self.collector.record(
            Trajectory(
                prompt=task,
                response=response,
                feedback="",
                judge_score=None,
                is_success=False,
            )
        )
        return response

    def force_evolution_step(self) -> dict:
        pending = self.collector.get_pending()
        if not pending: return {"status": "no_pending", "steps": 0}
        good = self._judge.filter_quality(pending) if self._judge else [t for t in pending if t.is_success]
        self.collector.mark_processed({t.id for t in pending})
        if not good: return {"status": "no_success", "total": len(pending), "steps": 0}
        exps = []
        for t in good:
            e = Experience(trajectory_id=t.id, prompt=t.prompt, chosen_response=t.response, source="live", judge_score=t.judge_score or 1.0)
            exps.append(e); self.replay_buffer.add(e)
        cfg = self.config.training
        n_rep = max(1, int(len(exps) * cfg.replay_mix_ratio / (1 - cfg.replay_mix_ratio)))
        batch = exps + self.replay_buffer.sample(n_rep)
        sw = self.model_manager.hot_swapper; snap = sw.snapshot()
        trainer = LoRASFTTrainer(
            self.model_manager.get_model(),
            self.model_manager.get_tokenizer(),
            cfg,
            disable_thinking=self.config.model.disable_thinking,
        )
        stats = trainer.train_on_experiences(batch)
        if stats["steps"] > 0:
            sw.stage_update(trainer.get_lora_state_dict()); sw.apply_if_ready(); self.model_manager.sync_inference_adapter()
        return {"status": "ok", "total": len(pending), "successful": len(good), **stats}

    def status(self) -> dict:
        r = {"collector": self.collector.stats(), "replay_buffer_size": self.replay_buffer.size(),
             "lora_updates": self.model_manager.hot_swapper.update_count if self.model_manager.hot_swapper else 0,
             "inference_backend": self.model_manager.inference_backend}
        if self._async: r["training"] = self._async.get_stats()
        if self._pool: r["adapters"] = self._pool.list_adapters()
        return r

    def save_checkpoint(self, path: str | Path):
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        if self._pool: self._pool.save_adapter("default", p / "adapter")
        self.replay_buffer.save(p / "replay_buffer.jsonl")

    def load_checkpoint(self, path: str | Path):
        p = Path(path)
        if (p / "replay_buffer.jsonl").exists(): self.replay_buffer.load(p / "replay_buffer.jsonl")
        adapter_dir = p / "adapter"
        adapter_weights = adapter_dir / "adapter_model.safetensors"
        if adapter_weights.exists():
            from safetensors.torch import load_file
            sw = self.model_manager.hot_swapper
            if sw is None:
                raise RuntimeError("ModelManager hot swapper is not initialized")
            sw.stage_update(load_file(str(adapter_weights)))
            sw.apply_if_ready()
            self.model_manager.sync_inference_adapter(force=True)
