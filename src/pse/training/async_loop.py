from __future__ import annotations
import threading
from pse.config import EvolutionConfig
from pse.experience.collector import ExperienceCollector
from pse.experience.replay_buffer import ReplayBuffer
from pse.experience.self_judge import SelfJudge
from pse.experience.types import Experience
from pse.model.base import ModelManager
from pse.training.trainer import LoRASFTTrainer
from pse.utils.logging import get_logger
log = get_logger("async_loop")

class AsyncTrainingLoop:
    def __init__(self, model_manager: ModelManager, collector: ExperienceCollector, replay_buffer: ReplayBuffer, config: EvolutionConfig, self_judge: SelfJudge | None = None):
        self._mm = model_manager; self._col = collector; self._rep = replay_buffer; self._cfg = config
        self._trainer: LoRASFTTrainer | None = None; self._thread: threading.Thread | None = None
        self._stop = threading.Event(); self._updates = 0; self._loss_hist: list[float] = []
        self._judge = self_judge

    def start(self):
        if self._thread and self._thread.is_alive(): return
        self._trainer = LoRASFTTrainer(
            self._mm.get_model(),
            self._mm.get_tokenizer(),
            self._cfg.training,
            disable_thinking=self._cfg.model.disable_thinking,
        )
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="pse-train"); self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread: self._thread.join(timeout=30)

    def is_running(self) -> bool: return self._thread is not None and self._thread.is_alive()
    def get_stats(self) -> dict:
        return {"running": self.is_running(), "updates": self._updates, "loss_history": list(self._loss_hist[-20:]), "replay_size": self._rep.size()}

    def _run(self):
        while not self._stop.is_set():
            if self._col.pending_count() < self._cfg.training.trigger_threshold:
                self._stop.wait(timeout=2.0); continue
            try: self._cycle()
            except Exception as e: log.error("Training cycle failed: %s", e, exc_info=True); self._stop.wait(timeout=5.0)

    def _cycle(self):
        cfg = self._cfg.training
        pending = self._col.get_pending(); self._col.mark_processed({t.id for t in pending})
        good = self._judge.filter_quality(pending) if self._judge else [t for t in pending if t.is_success]
        if not good: return
        exps = [Experience(trajectory_id=t.id, prompt=t.prompt, chosen_response=t.response, source="live", judge_score=t.judge_score or 1.0) for t in good]
        for exp in exps: self._rep.add(exp)
        n_rep = max(1, int(len(exps) * cfg.replay_mix_ratio / (1 - cfg.replay_mix_ratio)))
        batch = exps + self._rep.sample(n_rep)
        sw = self._mm.hot_swapper; snap = sw.snapshot()
        stats = self._trainer.train_on_experiences(batch, wait_fn=lambda: self._mm.wait_inference_idle(timeout=5.0))
        if stats["steps"] == 0: return
        self._loss_hist.append(stats["avg_loss"])
        rollback = False
        if self._cfg.rollback_on_regression and len(self._loss_hist) >= 2:
            if self._loss_hist[-1] > self._loss_hist[-2] * (1 + self._cfg.regression_threshold): rollback = True
        if rollback: sw.rollback(snap)
        else:
            sw.stage_update(self._trainer.get_lora_state_dict())
            sw.apply_if_ready()
            sync = getattr(self._mm, "sync_inference_adapter", None)
            if callable(sync): sync()
            self._updates += 1
