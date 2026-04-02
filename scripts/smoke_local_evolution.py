#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pse.config import EvolutionConfig
from pse.evolution.loop import EvolutionLoop
from pse.utils.logging import get_logger

log = get_logger("smoke_local")

TRAIN_SET = [
    ("23 + 47 = ?", "70"),
    ("156 - 89 = ?", "67"),
    ("12 * 15 = ?", "180"),
    ("144 / 12 = ?", "12"),
    ("35 + 78 = ?", "113"),
    ("200 - 136 = ?", "64"),
]

EVAL_SET = [
    ("234 + 567 = ?", "801"),
    ("17 * 23 = ?", "391"),
    ("450 - 178 = ?", "272"),
    ("288 / 12 = ?", "24"),
]


def format_task(question: str) -> str:
    return (
        "Solve the arithmetic problem. "
        "Return only the final numeric answer, with no explanation.\n\n"
        f"Question: {question}"
    )


def extract_number(text: str) -> str | None:
    patterns = [
        r"\*\*(?:Answer:?\s*)?(?:\$?\s*)?(\d+)\s*\$?\*\*",
        r"(?:=|is|equals)\s*\$?\s*(\d+)",
        r"Answer:?\s*\$?\s*(\d+)",
        r"\\boxed\{(\d+)\}",
        r"(\d+)\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, text)
        if matches:
            return matches[-1]
    return None


def evaluate(evo: EvolutionLoop, eval_set: list[tuple[str, str]], max_new_tokens: int) -> dict:
    correct = 0
    rows = []
    for question, expected in eval_set:
        response = evo.model_manager.generate(format_task(question), max_new_tokens=max_new_tokens, temperature=0.0)
        predicted = extract_number(response or "")
        ok = predicted == expected
        correct += int(ok)
        rows.append({
            "question": question,
            "expected": expected,
            "predicted": predicted,
            "ok": ok,
            "response": (response or "")[:160],
        })
    return {"correct": correct, "total": len(eval_set), "accuracy": 100.0 * correct / len(eval_set), "rows": rows}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--backend", choices=["hf", "vllm", "vllm_server"], default="hf")
    p.add_argument("--train-count", type=int, default=4)
    p.add_argument("--eval-count", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--trigger-threshold", type=int, default=4)
    p.add_argument("--max-steps-per-update", type=int, default=4)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--judge-threshold", type=float, default=0.5)
    args = p.parse_args()

    cfg = EvolutionConfig.from_yaml(args.config)
    cfg.model.inference_backend = args.backend
    cfg.model.disable_thinking = True
    cfg.training.trigger_threshold = args.trigger_threshold
    cfg.training.max_steps_per_update = args.max_steps_per_update
    cfg.training.micro_batch_size = args.micro_batch_size
    cfg.training.learning_rate = args.learning_rate
    cfg.self_judge.score_threshold = args.judge_threshold
    cfg.self_judge.max_judge_tokens = 128
    cfg.rollback_on_regression = False

    evo = EvolutionLoop(cfg)
    evo.initialize()

    train_set = TRAIN_SET[: args.train_count]
    eval_set = EVAL_SET[: args.eval_count]

    baseline = evaluate(evo, eval_set, args.max_new_tokens)
    log.info("Baseline: %d/%d = %.1f%%", baseline["correct"], baseline["total"], baseline["accuracy"])
    for row in baseline["rows"]:
        log.info("  %s expected=%s got=%s :: %s", row["question"], row["expected"], row["predicted"], row["response"])

    for question, _answer in train_set:
        response = evo.interact(format_task(question), max_new_tokens=args.max_new_tokens)
        log.info("Train interact: %s -> %s", question, (response or "")[:120])

    log.info("Collector before train step: %s", evo.collector.stats())
    stats = evo.force_evolution_step()
    log.info("Evolution stats: %s", stats)

    evolved = evaluate(evo, eval_set, args.max_new_tokens)
    log.info("Evolved: %d/%d = %.1f%%", evolved["correct"], evolved["total"], evolved["accuracy"])
    for row in evolved["rows"]:
        log.info("  %s expected=%s got=%s :: %s", row["question"], row["expected"], row["predicted"], row["response"])

    log.info("Status: %s", evo.status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
