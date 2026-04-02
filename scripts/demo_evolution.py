#!/usr/bin/env python3
"""End-to-end demo of PSE-Agent: online LoRA self-evolution loop.

Usage:
    python scripts/demo_evolution.py [--config configs/default.yaml] [--sync]

This demo:
1. Loads Qwen3-8B with LoRA
2. Runs baseline evaluation on math problems
3. Starts the self-evolution loop (async or sync)
4. Feeds training problems through interact()
5. Compares post-evolution performance vs baseline
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pse.config import EvolutionConfig
from pse.utils.logging import get_logger

log = get_logger("demo")

# Short, direct math problems for fast demo
MAX_NEW_TOKENS = 64  # Keep generation short for speed

TRAIN_PROBLEMS = [
    "23 + 47 = ?",
    "156 - 89 = ?",
    "12 * 15 = ?",
    "144 / 12 = ?",
    "60 km/h * 2.5 hours = ? km",
    "Area of rectangle 7x13 = ?",
    "15% of 200 = ?",
    "3 * $4.50 = ?",
    "Sum of 1 to 10 = ?",
    "x + 5 = 12, x = ?",
]

EVAL_PROBLEMS = [
    "234 + 567 = ?",
    "17 * 23 = ?",
    "75 km/h * 3 hours = ? km",
]


def format_task(problem: str) -> str:
    return (
        "Solve the problem. Return only the final answer, with no explanation.\n\n"
        f"Question: {problem}"
    )


def run_demo(config_path: str, sync: bool = False) -> None:
    config = EvolutionConfig.from_yaml(config_path)
    config.model.inference_backend = "hf"
    config.model.disable_thinking = True

    # For demo, lower thresholds for faster iteration
    config.training.trigger_threshold = 5
    config.training.max_steps_per_update = 10
    config.self_judge.max_judge_tokens = 128

    log.info("=== PSE-Agent Demo ===")
    log.info("Model: %s", config.model.name)
    log.info("Mode: %s", "synchronous" if sync else "asynchronous")

    from pse.evolution.loop import EvolutionLoop

    evo = EvolutionLoop(config)
    evo.initialize()

    # -- Baseline evaluation --
    log.info("\n--- Baseline Evaluation ---")
    baseline_responses = {}
    for prob in EVAL_PROBLEMS:
        resp = evo.model_manager.generate(format_task(prob), max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
        baseline_responses[prob] = resp
        log.info("Q: %s", prob)
        log.info("A: %s", resp[:120])

    # -- Training interactions --
    log.info("\n--- Training Interactions ---")

    if sync:
        # Synchronous mode: interact then force evolution step
        for i, prob in enumerate(TRAIN_PROBLEMS):
            resp = evo.interact(format_task(prob), max_new_tokens=MAX_NEW_TOKENS)
            log.info("[%d/%d] Q: %s → A: %s", i + 1, len(TRAIN_PROBLEMS), prob, resp[:80])

            if (i + 1) % config.training.trigger_threshold == 0:
                log.info("Forcing evolution step...")
                stats = evo.force_evolution_step()
                log.info("Evolution step result: %s", stats)
    else:
        # Async mode: start background training
        evo.start_evolution()
        for i, prob in enumerate(TRAIN_PROBLEMS):
            resp = evo.interact(format_task(prob), max_new_tokens=MAX_NEW_TOKENS)
            log.info("[%d/%d] Q: %s → A: %s", i + 1, len(TRAIN_PROBLEMS), prob, resp[:80])
            time.sleep(0.5)  # Give training thread time to process

        # Wait for training to process remaining experiences
        log.info("Waiting for training to finish...")
        time.sleep(10)
        evo.stop_evolution()

    # -- Post-evolution evaluation --
    log.info("\n--- Post-Evolution Evaluation ---")
    for prob in EVAL_PROBLEMS:
        resp = evo.model_manager.generate(format_task(prob), max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
        log.info("Q: %s", prob)
        log.info("Baseline: %s", baseline_responses[prob][:120])
        log.info("Evolved:  %s", resp[:120])
        log.info("")

    # -- Status report --
    log.info("\n--- Evolution Status ---")
    status = evo.status()
    for k, v in status.items():
        log.info("  %s: %s", k, v)

    # Save checkpoint
    evo.save_checkpoint("./checkpoints/demo")
    log.info("\n=== Demo Complete ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="PSE-Agent Evolution Demo")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML path")
    parser.add_argument("--sync", action="store_true", help="Use synchronous evolution (for debugging)")
    args = parser.parse_args()
    run_demo(args.config, sync=args.sync)


if __name__ == "__main__":
    main()
