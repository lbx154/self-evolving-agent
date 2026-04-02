#!/usr/bin/env python3
"""Evaluation script for the steering module.

Compares:
1. Frozen API bare (baseline)
2. Frozen API + steering module (verifiable feedback)
3. Frozen API + steering module (self-judge)        [ablation]
4. Frozen API + steering module (API judge)          [ablation]

Usage:
    PYTHONPATH=src python scripts/eval_steering.py [--rounds 3] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import requests

from pse.config import EvolutionConfig
from pse.experience.collector import ExperienceCollector
from pse.experience.replay_buffer import ReplayBuffer
from pse.feedback.code_exec import CodeExecutionVerifier
from pse.runtime.closed_api_agent import ClosedAPIAgent
from pse.runtime.closed_api_agent import _build_responses_url
from pse.steering.module import SteeringModule
from pse.steering.schema import SteeringObservation
from pse.utils.logging import get_logger

log = get_logger("eval")

# ---------- Eval tasks: (task_description, test_code) ----------
EVAL_TASKS = [
    (
        "Write a Python function `factorial(n)` that returns the factorial of a non-negative integer n.",
        "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120\nassert factorial(10) == 3628800\nprint('PASS')",
    ),
    (
        "Write a Python function `fibonacci(n)` that returns the n-th Fibonacci number (0-indexed, fib(0)=0, fib(1)=1).",
        "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(10) == 55\nassert fibonacci(20) == 6765\nprint('PASS')",
    ),
    (
        "Write a Python function `is_palindrome(s)` that returns True if the string s is a palindrome (case-insensitive, ignoring non-alphanumeric chars).",
        "assert is_palindrome('racecar') == True\nassert is_palindrome('hello') == False\nassert is_palindrome('A man a plan a canal Panama') == True\nassert is_palindrome('') == True\nprint('PASS')",
    ),
    (
        "Write a Python function `flatten(lst)` that flattens a nested list of integers into a single list.",
        "assert flatten([1, [2, 3], [4, [5, 6]]]) == [1, 2, 3, 4, 5, 6]\nassert flatten([]) == []\nassert flatten([1, 2, 3]) == [1, 2, 3]\nassert flatten([[1], [[2]], [[[3]]]]) == [1, 2, 3]\nprint('PASS')",
    ),
    (
        "Write a Python function `two_sum(nums, target)` that returns indices of two numbers that add up to target.",
        "r = two_sum([2, 7, 11, 15], 9)\nassert sorted(r) == [0, 1]\nr2 = two_sum([3, 2, 4], 6)\nassert sorted(r2) == [1, 2]\nprint('PASS')",
    ),
    (
        "Write a Python function `merge_sorted(a, b)` that merges two sorted lists into one sorted list.",
        "assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]\nassert merge_sorted([], [1, 2]) == [1, 2]\nassert merge_sorted([1], []) == [1]\nprint('PASS')",
    ),
    (
        "Write a Python function `max_subarray_sum(nums)` that returns the maximum sum of a contiguous subarray (Kadane's algorithm).",
        "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\nassert max_subarray_sum([1]) == 1\nassert max_subarray_sum([-1, -2, -3]) == -1\nprint('PASS')",
    ),
    (
        "Write a Python function `roman_to_int(s)` that converts a Roman numeral string to an integer.",
        "assert roman_to_int('III') == 3\nassert roman_to_int('IV') == 4\nassert roman_to_int('IX') == 9\nassert roman_to_int('MCMXCIV') == 1994\nprint('PASS')",
    ),
    (
        "Write a Python function `longest_common_prefix(strs)` that finds the longest common prefix among a list of strings.",
        "assert longest_common_prefix(['flower', 'flow', 'flight']) == 'fl'\nassert longest_common_prefix(['dog', 'racecar', 'car']) == ''\nassert longest_common_prefix(['a']) == 'a'\nassert longest_common_prefix([]) == ''\nprint('PASS')",
    ),
    (
        "Write a Python function `is_valid_parens(s)` that checks if a string of parentheses ()[]{{}} is valid.",
        "assert is_valid_parens('()[]{}') == True\nassert is_valid_parens('(]') == False\nassert is_valid_parens('([)]') == False\nassert is_valid_parens('{[]}') == True\nassert is_valid_parens('') == True\nprint('PASS')",
    ),
]

# Training tasks (separate from eval)
TRAIN_TASKS = [
    (
        "Write a Python function `gcd(a, b)` that returns the greatest common divisor of two positive integers.",
        "assert gcd(12, 8) == 4\nassert gcd(7, 13) == 1\nassert gcd(100, 25) == 25\nprint('PASS')",
    ),
    (
        "Write a Python function `reverse_words(s)` that reverses the order of words in a string.",
        "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  the sky is blue  ') == 'blue is sky the'\nprint('PASS')",
    ),
    (
        "Write a Python function `count_vowels(s)` that returns the number of vowels in a string.",
        "assert count_vowels('hello') == 2\nassert count_vowels('AEIOU') == 5\nassert count_vowels('xyz') == 0\nprint('PASS')",
    ),
    (
        "Write a Python function `binary_search(arr, target)` that returns the index of target in sorted array, or -1.",
        "assert binary_search([1, 2, 3, 4, 5], 3) == 2\nassert binary_search([1, 2, 3], 4) == -1\nassert binary_search([], 1) == -1\nprint('PASS')",
    ),
    (
        "Write a Python function `remove_duplicates(lst)` that returns a list with duplicates removed, preserving order.",
        "assert remove_duplicates([1, 2, 2, 3, 1, 4]) == [1, 2, 3, 4]\nassert remove_duplicates([]) == []\nprint('PASS')",
    ),
    (
        "Write a Python function `matrix_transpose(m)` that returns the transpose of a 2D matrix.",
        "assert matrix_transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]\nassert matrix_transpose([[1]]) == [[1]]\nprint('PASS')",
    ),
    (
        "Write a Python function `power(base, exp)` that computes base^exp without using ** operator (use recursion).",
        "assert power(2, 10) == 1024\nassert power(3, 0) == 1\nassert power(5, 3) == 125\nprint('PASS')",
    ),
    (
        "Write a Python function `intersection(a, b)` that returns the intersection of two lists (no duplicates).",
        "assert sorted(intersection([1,2,2,3], [2,3,4])) == [2, 3]\nassert intersection([], [1]) == []\nprint('PASS')",
    ),
]


def call_api_bare(task: str, api_base: str, api_key: str, model: str, max_tokens: int = 2048) -> str:
    """Call frozen API directly without steering."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = requests.post(
        _build_responses_url(api_base),
        headers=headers,
        json={"model": model, "input": task, "stream": False, "max_output_tokens": max_tokens},
        timeout=120,
    )
    resp.raise_for_status()
    return _extract_response_text(resp.json())


def _extract_response_text(data: dict) -> str:
    """Extract text from OpenAI Responses API format (handles reasoning items)."""
    for item in data.get("output", []):
        if item.get("type") == "message" and "content" in item:
            for content in item["content"]:
                if content.get("type") == "output_text" and "text" in content:
                    return content["text"]
    # Fallback: try first item with content
    for item in data.get("output", []):
        if "content" in item:
            for content in item["content"]:
                if "text" in content:
                    return content["text"]
    return ""


def evaluate_tasks(
    tasks: list[tuple[str, str]],
    solve_fn,
    label: str,
    metrics_path: Path | None = None,
) -> dict:
    """Run evaluation on a set of tasks."""
    results = []
    success_count = 0
    verifier = CodeExecutionVerifier(timeout=15)

    for task, test_code in tasks:
        output = solve_fn(task)
        result = verifier.verify_with_tests(task, output, test_code)
        if result.success:
            success_count += 1
        results.append({
            "task": task[:80],
            "success": result.success,
            "score": result.score,
            "feedback": result.feedback_text[:200],
            "output_preview": output[:200],
        })

    accuracy = success_count / len(tasks) * 100
    log.info("=== %s: %d/%d (%.1f%%) ===", label, success_count, len(tasks), accuracy)
    for r in results:
        s = "PASS" if r["success"] else "FAIL"
        log.info("  [%s] %s", s, r["task"])

    summary = {"label": label, "accuracy": accuracy, "correct": success_count, "total": len(tasks), "results": results}

    if metrics_path:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "a") as f:
            f.write(json.dumps(summary) + "\n")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", default=os.environ.get("API_BASE", "https://ai4m6.openai.azure.com/openai/v1"))
    parser.add_argument("--model", default=os.environ.get("MODEL", "gpt-5.4-6"))
    parser.add_argument("--rounds", type=int, default=3, help="Training evolution rounds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    api_key = os.environ.get("OPENAI_API_KEY", "")

    random.seed(args.seed)
    output_dir = Path(args.output_dir)
    metrics_path = output_dir / f"metrics_seed{args.seed}.jsonl"

    log.info("=== Steering Module Evaluation ===")
    log.info("API: %s  Model: %s  Rounds: %d  Seed: %d", args.api_base, args.model, args.rounds, args.seed)

    # --- 1. Baseline: frozen API bare ---
    log.info("\n>>> BASELINE: Frozen API bare")
    baseline = evaluate_tasks(
        EVAL_TASKS,
        lambda task: call_api_bare(task, args.api_base, api_key, args.model),
        "Baseline (bare API)",
        metrics_path,
    )

    # --- 2. Setup steering module ---
    config = EvolutionConfig()
    config.training.trigger_threshold = 4
    config.training.max_steps_per_update = 20
    config.training.micro_batch_size = 2
    config.training.learning_rate = 5e-5
    config.rollback_on_regression = False

    from pse.evolution.loop import EvolutionLoop

    evo = EvolutionLoop(config)
    evo.initialize()
    steering = SteeringModule(evo.model_manager, max_new_tokens=512)
    verifier = CodeExecutionVerifier(timeout=15)

    agent = ClosedAPIAgent(
        api_base=args.api_base,
        api_key=api_key,
        model=args.model,
        steering=steering,
        verifier=verifier,
        collector=evo.collector,
        replay_buffer=evo.replay_buffer,
        max_retries=1,
    )

    # --- 3. Training rounds ---
    log.info("\n>>> TRAINING: %d rounds x %d tasks", args.rounds, len(TRAIN_TASKS))
    for round_num in range(args.rounds):
        log.info("\n--- Round %d ---", round_num + 1)
        round_success = 0
        for task, test_code in TRAIN_TASKS:
            result = agent.solve(task, test_code=test_code)
            if result["success"]:
                round_success += 1
            log.info("  [%s] %s (attempts=%d)", "PASS" if result["success"] else "FAIL", task[:50], result["attempts"])

        log.info("Round %d: %d/%d succeeded", round_num + 1, round_success, len(TRAIN_TASKS))

        # Force evolution step
        stats = evo.force_evolution_step()
        log.info("Evolution step: %s", stats)

    # --- 4. Post-evolution evaluation ---
    log.info("\n>>> POST-EVOLUTION: Steering module")
    evolved = evaluate_tasks(
        EVAL_TASKS,
        lambda task: agent.solve(task)["output"],
        "Evolved (steering + verifiable feedback)",
        metrics_path,
    )

    # --- 5. Summary ---
    log.info("\n" + "=" * 60)
    log.info("RESULTS SUMMARY")
    log.info("  Baseline (bare API):     %.1f%% (%d/%d)", baseline["accuracy"], baseline["correct"], baseline["total"])
    log.info("  Evolved (steering):      %.1f%% (%d/%d)", evolved["accuracy"], evolved["correct"], evolved["total"])
    log.info("  Improvement:             %+.1f%%", evolved["accuracy"] - baseline["accuracy"])
    log.info("  Evolution status:        %s", evo.status())
    log.info("=" * 60)

    # Save checkpoint
    evo.save_checkpoint(str(output_dir / "checkpoint"))


if __name__ == "__main__":
    main()
