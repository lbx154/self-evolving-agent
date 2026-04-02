"""Dataset loaders for evaluation benchmarks."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from datasets import load_dataset


@dataclass
class CodingTask:
    """A coding task with prompt and test code."""

    task_id: str
    prompt: str
    test_code: str
    entry_point: str
    canonical_solution: str = ""
    libs: list[str] | None = None


STDLIB = frozenset({
    "random", "itertools", "collections", "functools", "math", "os", "sys",
    "re", "string", "datetime", "json", "csv", "io", "hashlib", "heapq",
    "bisect", "copy", "operator", "typing", "abc", "enum", "struct", "time",
    "calendar", "statistics", "textwrap", "unittest", "glob", "pathlib",
    "tempfile", "shutil", "subprocess", "threading", "queue", "socket",
    "http", "urllib", "html", "xml", "logging", "argparse", "configparser",
    "pickle", "sqlite3", "zipfile", "gzip", "base64", "uuid", "decimal",
    "fractions",
})


def load_bigcodebench(
    split: str = "v0.1.2",
    stdlib_only: bool = True,
    max_tasks: int | None = None,
) -> list[CodingTask]:
    """Load BigCodeBench from HuggingFace.

    Args:
        split: Dataset version split.
        stdlib_only: If True, only include tasks using stdlib.
        max_tasks: Limit number of tasks.
    """
    ds = load_dataset("bigcode/bigcodebench", split=split)
    tasks = []

    for item in ds:
        libs = ast.literal_eval(item["libs"])
        if stdlib_only and not all(lib in STDLIB for lib in libs):
            continue

        # Build the test code: need to define the function first
        # BigCodeBench test code uses unittest, we wrap it for execution
        test_code = _wrap_bigcodebench_test(item["test"], item["entry_point"])

        tasks.append(CodingTask(
            task_id=item["task_id"],
            prompt=item["instruct_prompt"],
            test_code=test_code,
            entry_point=item["entry_point"],
            canonical_solution=item["canonical_solution"],
            libs=libs,
        ))

        if max_tasks and len(tasks) >= max_tasks:
            break

    return tasks


def _wrap_bigcodebench_test(test_code: str, entry_point: str) -> str:
    """Wrap BigCodeBench unittest code for standalone execution."""
    # The test code imports unittest and defines TestCases class
    # We need to add a runner at the end
    runner = f"""
if __name__ == '__main__':
    unittest.main(exit=False, verbosity=0)
"""
    return test_code + runner


def load_humaneval_plus(max_tasks: int | None = None) -> list[CodingTask]:
    """Load HumanEval+ from EvalPlus."""
    ds = load_dataset("evalplus/humanevalplus", split="test")
    tasks = []

    for item in ds:
        tasks.append(CodingTask(
            task_id=item["task_id"],
            prompt=item["prompt"],
            test_code=item["test"],
            entry_point=item["entry_point"],
            canonical_solution=item["canonical_solution"],
        ))

        if max_tasks and len(tasks) >= max_tasks:
            break

    return tasks


def load_livecodebench(
    test_files: list[str] | None = None,
    difficulty: str | None = None,
    max_tasks: int | None = None,
) -> list[CodingTask]:
    """Load LiveCodeBench from HuggingFace Hub (JSONL files).

    Args:
        test_files: Which JSONL files to load. Default: all.
        difficulty: Filter by difficulty ('easy', 'medium', 'hard').
        max_tasks: Limit number of tasks.
    """
    import json
    from huggingface_hub import hf_hub_download

    if test_files is None:
        test_files = ["test.jsonl", "test2.jsonl", "test3.jsonl",
                       "test4.jsonl", "test5.jsonl", "test6.jsonl"]

    all_data = []
    stop_early = False
    for fname in test_files:
        path = hf_hub_download("livecodebench/code_generation_lite", fname, repo_type="dataset")
        with open(path) as f:
            for line in f:
                all_data.append(json.loads(line))
                if max_tasks is not None and difficulty is None and len(all_data) >= max_tasks:
                    stop_early = True
                    break
        if stop_early:
            break

    tasks = []
    for item in all_data:
        if difficulty and item.get("difficulty") != difficulty:
            continue

        # Parse public test cases
        tc_raw = item.get("public_test_cases", "[]")
        if isinstance(tc_raw, str):
            tc = json.loads(tc_raw)
        else:
            tc = tc_raw

        if not tc:
            continue

        # Build test code for stdin/stdout format
        test_code = _build_livecodebench_test(tc)

        tasks.append(CodingTask(
            task_id=item["question_id"],
            prompt=item["question_content"],
            test_code=test_code,
            entry_point="__main__",  # Full program, not a function
            canonical_solution="",
        ))

        if max_tasks and len(tasks) >= max_tasks:
            break

    return tasks


def _build_livecodebench_test(test_cases: list[dict]) -> str:
    """Build test harness for LiveCodeBench stdin/stdout problems.

    Returns a JSON-encoded list of test cases. The baseline runner will
    execute the code as a subprocess, feeding stdin and checking stdout.
    This is NOT Python code to append — it's metadata for the runner.
    """
    import json
    return json.dumps(test_cases)
