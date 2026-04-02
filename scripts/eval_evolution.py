#!/usr/bin/env python3
"""Rigorous before/after evaluation of the evolution loop.

Runs more training iterations and measures accuracy on held-out problems.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pse.config import EvolutionConfig
from pse.evolution.loop import EvolutionLoop
from pse.utils.logging import get_logger

log = get_logger("eval")

# Training set: problems with known answers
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

# Held-out eval set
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


def format_task(question: str) -> str:
    return (
        "Solve the arithmetic problem. "
        "Return only the final numeric answer, with no explanation.\n\n"
        f"Question: {question}"
    )


def extract_number(text: str) -> str | None:
    """Extract the final numeric answer from model output."""
    # Look for patterns like "= 70", "Answer: 70", "is 70", "**70**"
    patterns = [
        r'\*\*(?:Answer:?\s*)?(?:\$?\s*)?(\d+)\s*\$?\*\*',  # **Answer: 70** or **70**
        r'(?:=|is|equals)\s*\$?\s*(\d+)',                      # = 70, is 70
        r'Answer:?\s*\$?\s*(\d+)',                              # Answer: 70
        r'\\boxed\{(\d+)\}',                                   # \boxed{70}
        r'(\d+)\s*$',                                          # trailing number
    ]
    for pat in patterns:
        matches = re.findall(pat, text)
        if matches:
            return matches[-1]  # Take the last match (usually the final answer)
    return None


def evaluate(evo: EvolutionLoop, eval_set: list[tuple[str, str]], label: str) -> dict:
    """Run evaluation and return accuracy stats."""
    correct = 0
    total = len(eval_set)
    results = []

    for question, expected in eval_set:
        response = evo.model_manager.generate(format_task(question), max_new_tokens=128, temperature=0.0)
        predicted = extract_number(response)
        is_correct = predicted == expected
        if is_correct:
            correct += 1
        results.append({
            "q": question,
            "expected": expected,
            "predicted": predicted,
            "correct": is_correct,
            "response": response[:150],
        })

    accuracy = correct / total * 100
    log.info("=== %s: %d/%d correct (%.1f%%) ===", label, correct, total, accuracy)
    for r in results:
        status = "✓" if r["correct"] else "✗"
        log.info("  %s %s → expected=%s, got=%s", status, r["q"], r["expected"], r["predicted"])
        if not r["correct"]:
            log.info("    Response: %s", r["response"][:100])

    return {"accuracy": accuracy, "correct": correct, "total": total, "results": results}


def main() -> None:
    config = EvolutionConfig.from_yaml("configs/default.yaml")
    config.model.inference_backend = "hf"
    config.model.disable_thinking = True
    config.training.trigger_threshold = 5
    config.training.max_steps_per_update = 30  # More training steps
    config.training.micro_batch_size = 4
    config.training.learning_rate = 5e-5  # Slightly higher LR for faster learning
    config.self_judge.score_threshold = 0.5  # Accept more samples
    config.rollback_on_regression = False  # Don't rollback during aggressive training

    log.info("=== Rigorous Evolution Evaluation ===")

    evo = EvolutionLoop(config)
    evo.initialize()

    # --- Baseline ---
    log.info("\n>>> BASELINE EVALUATION")
    baseline = evaluate(evo, EVAL_SET, "Baseline")

    # --- Training: multiple rounds ---
    log.info("\n>>> TRAINING PHASE (3 rounds x 20 problems)")
    for round_num in range(3):
        log.info("\n--- Training Round %d ---", round_num + 1)
        for q, _a in TRAIN_SET:
            evo.interact(format_task(q), max_new_tokens=128)

        # Force evolution step
        stats = evo.force_evolution_step()
        log.info("Round %d evolution: %s", round_num + 1, stats)

    # --- Post-evolution ---
    log.info("\n>>> POST-EVOLUTION EVALUATION")
    evolved = evaluate(evo, EVAL_SET, "Post-Evolution")

    # --- Summary ---
    log.info("\n" + "=" * 50)
    log.info("SUMMARY")
    log.info("  Baseline accuracy:  %.1f%% (%d/%d)",
             baseline["accuracy"], baseline["correct"], baseline["total"])
    log.info("  Evolved accuracy:   %.1f%% (%d/%d)",
             evolved["accuracy"], evolved["correct"], evolved["total"])
    diff = evolved["accuracy"] - baseline["accuracy"]
    log.info("  Improvement:        %+.1f%%", diff)
    log.info("  Evolution status:   %s", evo.status())
    log.info("=" * 50)


if __name__ == "__main__":
    main()
