#!/usr/bin/env python3
"""Baseline benchmark: gpt-5.4-6 on BigCodeBench + LiveCodeBench.

Uses Azure OpenAI Responses API with concurrent requests.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verifier import CodeExecutionVerifier

# --- Config ---
API_BASE = "https://ai4m6.openai.azure.com/openai/v1"
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = "gpt-5.4-6"
MAX_OUTPUT_TOKENS = 66666
CONCURRENCY = 100
TIMEOUT = 120


def call_api(prompt: str) -> str:
    """Call Azure OpenAI Responses API."""
    resp = requests.post(
        f"{API_BASE}/responses",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
        json={
            "model": MODEL,
            "input": prompt,
            "stream": False,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        },
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    for item in data.get("output", []):
        if item.get("type") == "message" and "content" in item:
            for c in item["content"]:
                if "text" in c:
                    return c["text"]
    # Fallback
    for item in data.get("output", []):
        if "content" in item:
            for c in item["content"]:
                if "text" in c:
                    return c["text"]
    return ""


def eval_task(task_id: str, prompt: str, test_code: str, verifier: CodeExecutionVerifier) -> dict:
    """Evaluate a single task."""
    try:
        output = call_api(prompt)
    except Exception as e:
        return {"id": task_id, "pass": False, "error": f"api_error: {e}"}

    if not output:
        return {"id": task_id, "pass": False, "error": "empty_response"}

    code = verifier.extract_code(output)
    if not code:
        return {"id": task_id, "pass": False, "error": "no_code", "output_preview": output[:200]}

    full = code + "\n\n" + test_code
    result = verifier._execute(full)
    return {
        "id": task_id,
        "pass": result.success,
        "error": result.metadata.get("error_type", "ok") if result.success else result.metadata.get("error_type", "unknown"),
        "feedback": result.feedback_text[:200] if not result.success else "",
    }


def load_and_run_bigcodebench(n: int, verifier: CodeExecutionVerifier) -> list[dict]:
    from dataset_loader import load_bigcodebench
    tasks = load_bigcodebench(stdlib_only=True, max_tasks=n)
    print(f"BigCodeBench: {len(tasks)} stdlib tasks loaded", flush=True)

    jobs = []
    for t in tasks:
        prompt = (
            f"Write a Python function called `{t.entry_point}` that does the following:\n\n"
            f"{t.prompt}\n\nReturn ONLY the Python function code. No examples, no explanations, no markdown."
        )
        jobs.append((t.task_id, prompt, t.test_code))

    return run_concurrent(jobs, verifier, "BigCodeBench")


def load_and_run_livecodebench(n: int, verifier: CodeExecutionVerifier) -> list[dict]:
    from dataset_loader import load_livecodebench
    tasks = load_livecodebench(max_tasks=n)
    if not tasks:
        print("LiveCodeBench: no tasks loaded, skipping", flush=True)
        return []
    print(f"LiveCodeBench: {len(tasks)} tasks loaded", flush=True)

    jobs = []
    for t in tasks:
        prompt = (
            f"{t.prompt}\n\n"
            f"Write a complete Python program that reads from stdin and writes to stdout. "
            f"Return ONLY the Python code. No examples, no explanations, no markdown."
        )
        # test_code is JSON-encoded list of {input, output} dicts
        jobs.append((t.task_id, prompt, t.test_code))

    return run_concurrent_lcb(jobs, verifier, "LiveCodeBench")


def eval_task_lcb(task_id: str, prompt: str, test_cases_json: str, verifier: CodeExecutionVerifier) -> dict:
    """Evaluate a LiveCodeBench task: run code with stdin, check stdout."""
    import json as _json
    try:
        output = call_api(prompt)
    except Exception as e:
        return {"id": task_id, "pass": False, "error": f"api_error: {e}"}

    code = verifier.extract_code(output)
    if not code:
        return {"id": task_id, "pass": False, "error": "no_code", "output_preview": output[:200]}

    test_cases = _json.loads(test_cases_json)
    for i, tc in enumerate(test_cases):
        stdin_data = tc["input"]
        expected = tc["output"].strip()
        result = verifier._execute_with_stdin(code, stdin_data)
        if not result.success:
            return {"id": task_id, "pass": False, "error": result.metadata.get("error_type", "runtime"),
                    "feedback": f"tc{i}: {result.feedback_text[:150]}"}
        actual = result.metadata.get("stdout", "").strip()
        if actual != expected:
            return {"id": task_id, "pass": False, "error": "wrong_answer",
                    "feedback": f"tc{i}: expected {expected[:50]!r}, got {actual[:50]!r}"}

    return {"id": task_id, "pass": True, "error": "ok"}


def run_concurrent_lcb(jobs: list[tuple], verifier: CodeExecutionVerifier, label: str) -> list[dict]:
    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {
            pool.submit(eval_task_lcb, tid, prompt, test, verifier): tid
            for tid, prompt, test in jobs
        }
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            status = "PASS" if r["pass"] else f"FAIL ({r['error']})"
            print(f"[{label} {i}/{len(jobs)}] {status} {r['id']}", flush=True)
            results.append(r)
    elapsed = time.time() - t0
    s = sum(1 for r in results if r["pass"])
    print(f"\n=== {label}: {s}/{len(results)} = {s/len(results)*100:.1f}% ({elapsed:.0f}s) ===\n", flush=True)
    return results


def run_concurrent(jobs: list[tuple], verifier: CodeExecutionVerifier, label: str) -> list[dict]:
    results = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {
            pool.submit(eval_task, tid, prompt, test, verifier): tid
            for tid, prompt, test in jobs
        }
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            status = "PASS" if r["pass"] else f"FAIL ({r['error']})"
            print(f"[{label} {i}/{len(jobs)}] {status} {r['id']}", flush=True)
            results.append(r)

    elapsed = time.time() - t0
    s = sum(1 for r in results if r["pass"])
    print(f"\n=== {label}: {s}/{len(results)} = {s/len(results)*100:.1f}% ({elapsed:.0f}s) ===\n", flush=True)
    return results


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 266
    verifier = CodeExecutionVerifier(timeout=15)

    all_results = {}

    # BigCodeBench
    bcb = load_and_run_bigcodebench(n, verifier)
    all_results["bigcodebench"] = bcb

    # LiveCodeBench (if available)
    lcb = load_and_run_livecodebench(min(n, 100), verifier)
    if lcb:
        all_results["livecodebench"] = lcb

    # Save
    Path("results").mkdir(exist_ok=True)
    with open("results/baseline_all.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Summary
    print("\n" + "=" * 50, flush=True)
    print("SUMMARY", flush=True)
    for name, res in all_results.items():
        if res:
            s = sum(1 for r in res if r["pass"])
            print(f"  {name}: {s}/{len(res)} = {s/len(res)*100:.1f}%", flush=True)

            from collections import Counter
            fails = Counter(r["error"] for r in res if not r["pass"])
            if fails:
                print(f"    failures: {dict(fails)}", flush=True)
    print("=" * 50, flush=True)


if __name__ == "__main__":
    main()
