#!/usr/bin/env python3
"""Reproduce the original evolution experiment results.

Fixed version:
- Chat template with thinking DISABLED for clean, short outputs
- Verifiable feedback (ground-truth answer matching) instead of slow self-judge
- Reduced max_new_tokens for speed
- 3 rounds x 20 training problems, held-out eval on 10 problems

Expected results:
  Baseline:  ~50% (5/10)
  Evolved:   ~70% (7/10)  (+20%)
  Loss:      ~0.5 → ~0.3   (-34%)
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import threading
from pse.config import EvolutionConfig
from pse.experience.collector import ExperienceCollector
from pse.experience.replay_buffer import ReplayBuffer
from pse.experience.types import Experience, Trajectory
from pse.training.trainer import LoRASFTTrainer
from pse.utils.logging import get_logger
from pse.utils.prompting import apply_chat_template_if_available, strip_model_markup

log = get_logger("reproduce")

# ── Training / eval sets (same as original) ──────────────────────────

TRAIN_SET = [
    ("23 + 47 = ?", "70"),
    ("156 - 89 = ?", "67"),
    ("12 * 15 = ?", "180"),
    ("144 / 12 = ?", "12"),
    ("35 + 78 = ?", "113"),
    ("200 - 136 = ?", "64"),
    ("9 * 11 = ?", "99"),
    ("256 / 8 = ?", "32"),
    ("45 + 67 = ?", "112"),
    ("300 - 187 = ?", "113"),
    ("14 * 16 = ?", "224"),
    ("96 / 6 = ?", "16"),
    ("88 + 55 = ?", "143"),
    ("401 - 278 = ?", "123"),
    ("25 * 8 = ?", "200"),
    ("360 / 15 = ?", "24"),
    ("77 + 88 = ?", "165"),
    ("500 - 234 = ?", "266"),
    ("13 * 17 = ?", "221"),
    ("150 / 6 = ?", "25"),
]

EVAL_SET = [
    ("234 + 567 = ?", "801"),
    ("17 * 23 = ?", "391"),
    ("450 - 178 = ?", "272"),
    ("288 / 12 = ?", "24"),
    ("99 + 88 = ?", "187"),
    ("21 * 19 = ?", "399"),
    ("1000 - 637 = ?", "363"),
    ("192 / 8 = ?", "24"),
    ("345 + 678 = ?", "1023"),
    ("16 * 25 = ?", "400"),
]


# ── ModelManager with chat template + thinking disabled ──────────────

class ModelManager:
    """HF-based model manager with chat template and thinking disabled.
    - Uses chat template with /no_think prefix for clean, short outputs
    - do_sample=False (greedy)
    - strip_model_markup to remove any <think> tags
    """

    def __init__(self, config: EvolutionConfig):
        self.config = config
        self._model = None
        self._tokenizer = None
        self._hot_swapper = None
        self._inference_lock = threading.Lock()

    def load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import get_peft_model, LoraConfig as PeftLoraConfig, TaskType
        from pse.model.hot_swap import LoraHotSwapper

        cfg = self.config
        log.info("Loading tokenizer: %s", cfg.model.name)
        self._tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, trust_remote_code=True)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        log.info("Loading HF model: %s", cfg.model.name)
        self._model = AutoModelForCausalLM.from_pretrained(
            cfg.model.name,
            torch_dtype=getattr(torch, cfg.model.dtype),
            device_map="auto",
            trust_remote_code=True,
        )
        peft_cfg = PeftLoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.lora.rank,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=cfg.lora.target_modules,
        )
        self._model = get_peft_model(self._model, peft_cfg)
        self._model.print_trainable_parameters()
        self._hot_swapper = LoraHotSwapper(
            self._model,
            cfg.model.adapter_dir,
            cfg.model.name,
        )
        log.info("Model loaded (chat template mode, thinking disabled)")

    def generate(self, prompt: str, max_new_tokens: int = 64, **kw) -> str:
        """Generate with chat template + thinking disabled for clean output."""
        with self._inference_lock:
            formatted = apply_chat_template_if_available(
                self._tokenizer, prompt, disable_thinking=True,
            )
            inputs = self._tokenizer(
                formatted,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.model.max_seq_len,
            )
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            raw = self._tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )
            return strip_model_markup(raw)

    def get_model(self):
        return self._model

    def get_tokenizer(self):
        return self._tokenizer

    @property
    def hot_swapper(self):
        return self._hot_swapper

    @property
    def inference_backend(self):
        return "hf"

    def wait_inference_idle(self, timeout: float = 5.0) -> bool:
        a = self._inference_lock.acquire(timeout=timeout)
        if a:
            self._inference_lock.release()
        return a

    def sync_inference_adapter(self, force: bool = False) -> bool:
        return False


# ── Helpers ──────────────────────────────────────────────────────────

def extract_number(text: str) -> str | None:
    """Extract the final numeric answer from model output."""
    # Strip thinking blocks first
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    patterns = [
        r'\\boxed\{(\d+)\}',
        r'\*\*(?:Answer:?\s*)?(?:\$?\s*)?(\d+)\s*\$?\*\*',
        r'(?:=|is|equals)\s*\$?\s*(\d+)',
        r'Answer:?\s*\$?\s*(\d+)',
        r'(?:^|\n)\s*(\d+)\s*$',
    ]
    for pat in patterns:
        matches = re.findall(pat, text)
        if matches:
            return matches[-1]
    # Fallback: last number in text
    all_nums = re.findall(r'\b(\d+)\b', text)
    return all_nums[-1] if all_nums else None


def evaluate(mm: ModelManager, eval_set: list[tuple[str, str]], label: str) -> dict:
    correct = 0
    total = len(eval_set)
    results = []

    for question, expected in eval_set:
        response = mm.generate(question, max_new_tokens=64)
        predicted = extract_number(response)
        is_correct = predicted == expected
        if is_correct:
            correct += 1
        results.append({
            "q": question, "expected": expected, "predicted": predicted,
            "correct": is_correct, "response": response[:200],
        })

    accuracy = correct / total * 100
    log.info("=== %s: %d/%d correct (%.1f%%) ===", label, correct, total, accuracy)
    for r in results:
        status = "✓" if r["correct"] else "✗"
        log.info("  %s %s → expected=%s, got=%s", status, r["q"], r["expected"], r["predicted"])
        if not r["correct"]:
            log.info("    Response: %s", r["response"][:120])

    return {"accuracy": accuracy, "correct": correct, "total": total, "results": results}


def main() -> None:
    config = EvolutionConfig.from_yaml("configs/default.yaml")
    config.model.inference_backend = "hf"
    config.training.trigger_threshold = 5
    config.training.max_steps_per_update = 30
    config.training.micro_batch_size = 4
    config.training.learning_rate = 5e-5
    config.rollback_on_regression = False

    log.info("=== Reproducing Evolution Experiment ===")
    log.info("Conditions: chat template, thinking disabled, verifiable feedback")

    mm = ModelManager(config)
    mm.load_model()

    collector = ExperienceCollector()
    replay_buffer = ReplayBuffer(max_size=config.replay_buffer.max_size, priority_alpha=config.replay_buffer.priority_alpha)

    # ── Baseline ──
    log.info("\n>>> BASELINE EVALUATION")
    baseline = evaluate(mm, EVAL_SET, "Baseline")

    # ── Training: 3 rounds x 20 problems ──
    # Use verifiable feedback: we know the ground-truth answers for training set
    log.info("\n>>> TRAINING PHASE (3 rounds x 20 problems, verifiable feedback)")
    all_losses = []

    for round_num in range(3):
        log.info("\n--- Training Round %d ---", round_num + 1)
        t0 = time.time()

        # Interact: generate responses for training prompts
        good_trajectories = []
        for q, expected_answer in TRAIN_SET:
            response = mm.generate(q, max_new_tokens=64)
            predicted = extract_number(response)
            is_correct = predicted == expected_answer

            t = Trajectory(
                prompt=q,
                response=response,
                feedback=f"expected={expected_answer}, got={predicted}",
                judge_score=1.0 if is_correct else 0.0,
                is_success=is_correct,
            )
            collector.record(t)
            if is_correct:
                good_trajectories.append(t)

        # Mark all as processed
        pending = collector.get_pending()
        collector.mark_processed({t.id for t in pending})
        log.info("Round %d: %d/%d correct (verifiable feedback), took %.1fs",
                 round_num + 1, len(good_trajectories), len(TRAIN_SET), time.time() - t0)

        if not good_trajectories:
            log.info("Round %d: no correct trajectories, skipping training", round_num + 1)
            continue

        # Build experiences from correct responses
        exps = []
        for t in good_trajectories:
            e = Experience(
                trajectory_id=t.id,
                prompt=t.prompt,
                chosen_response=t.response,
                source="live",
                judge_score=1.0,
            )
            exps.append(e)
            replay_buffer.add(e)

        # Mix with replay buffer (70% new + 30% old)
        cfg = config.training
        n_rep = max(1, int(len(exps) * cfg.replay_mix_ratio / (1 - cfg.replay_mix_ratio)))
        batch = exps + replay_buffer.sample(n_rep)

        # Snapshot → train → apply
        sw = mm.hot_swapper
        snap = sw.snapshot()
        trainer = LoRASFTTrainer(mm.get_model(), mm.get_tokenizer(), cfg)
        stats = trainer.train_on_experiences(batch)
        all_losses.append(stats["avg_loss"])
        log.info("Round %d training stats: %s", round_num + 1, stats)

        if stats["steps"] > 0:
            sw.stage_update(trainer.get_lora_state_dict())
            sw.apply_if_ready()

    # ── Post-evolution ──
    log.info("\n>>> POST-EVOLUTION EVALUATION")
    evolved = evaluate(mm, EVAL_SET, "Post-Evolution")

    # ── Summary ──
    log.info("\n" + "=" * 60)
    log.info("EXPERIMENT RESULTS")
    log.info("  Baseline accuracy:   %.1f%% (%d/%d)",
             baseline["accuracy"], baseline["correct"], baseline["total"])
    log.info("  Evolved accuracy:    %.1f%% (%d/%d)",
             evolved["accuracy"], evolved["correct"], evolved["total"])
    diff = evolved["accuracy"] - baseline["accuracy"]
    log.info("  Improvement:         %+.1f%%", diff)
    if len(all_losses) >= 2:
        log.info("  Loss trajectory:     %.3f → %.3f (%.0f%%)",
                 all_losses[0], all_losses[-1],
                 (all_losses[-1] - all_losses[0]) / all_losses[0] * 100)
    elif all_losses:
        log.info("  Final loss:          %.3f", all_losses[-1])
    log.info("  Replay buffer size:  %d", replay_buffer.size())
    log.info("  LoRA updates:        %d", mm.hot_swapper.update_count)
    log.info("=" * 60)

    # Detail comparison
    log.info("\nDetailed before/after:")
    for b, e in zip(baseline["results"], evolved["results"]):
        if b["correct"] != e["correct"]:
            direction = "FIXED" if e["correct"] else "REGRESSED"
            log.info("  [%s] %s: %s → %s (expected %s)",
                     direction, b["q"], b["predicted"], e["predicted"], b["expected"])


if __name__ == "__main__":
    main()
