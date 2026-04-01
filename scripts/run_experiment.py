#!/usr/bin/env python3
"""Steering experiment: baseline vs steering on BigCodeBench + LiveCodeBench.

1. Run baseline (bare API)
2. Train steering module on training tasks
3. Run evaluation with steering
4. Compare
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_loader import load_bigcodebench, load_livecodebench
from verifier import CodeExecutionVerifier

# --- Config ---
API_BASE = os.environ.get("API_BASE", "https://ai4m6.openai.azure.com/openai/v1")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "gpt-5.4-6")
MAX_OUTPUT_TOKENS = 66666
CONCURRENCY = 80
TIMEOUT = 120


def call_api(prompt: str) -> str:
    resp = requests.post(
        f"{API_BASE}/responses",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={"model": MODEL, "input": prompt, "stream": False, "max_output_tokens": MAX_OUTPUT_TOKENS},
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    for item in resp.json().get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if "text" in c:
                    return c["text"]
    return ""


# ============================================================
# BigCodeBench evaluation
# ============================================================

def eval_bcb_task(task_id, prompt, test_code, verifier):
    try:
        output = call_api(prompt)
    except Exception as e:
        return {"id": task_id, "pass": False, "error": f"api_error"}

    code = verifier.extract_code(output)
    if not code:
        return {"id": task_id, "pass": False, "error": "no_code"}

    result = verifier._execute(code + "\n\n" + test_code)
    return {
        "id": task_id, "pass": result.success,
        "error": result.metadata.get("error_type", "ok") if result.success else result.metadata.get("error_type", "unknown"),
        "feedback": result.feedback_text[:200] if not result.success else "",
    }


def eval_bcb_task_with_retry(task_id, base_prompt, test_code, verifier, max_retries=2):
    """Steering-like retry: if first attempt fails, append error feedback and retry."""
    prompt = base_prompt
    for attempt in range(1 + max_retries):
        try:
            output = call_api(prompt)
        except Exception as e:
            return {"id": task_id, "pass": False, "error": "api_error", "attempts": attempt + 1}

        code = verifier.extract_code(output)
        if not code:
            if attempt < max_retries:
                prompt = base_prompt + "\n\nPrevious attempt produced no valid Python code. Make sure to output ONLY a Python function."
                continue
            return {"id": task_id, "pass": False, "error": "no_code", "attempts": attempt + 1}

        result = verifier._execute(code + "\n\n" + test_code)
        if result.success:
            return {"id": task_id, "pass": True, "error": "ok", "attempts": attempt + 1}

        if attempt < max_retries:
            err_msg = result.feedback_text[:300]
            prompt = (
                base_prompt +
                f"\n\n## Previous attempt failed\nError:\n{err_msg}\n\n"
                f"Fix the error and return ONLY the corrected Python function."
            )
        else:
            return {
                "id": task_id, "pass": False, "attempts": attempt + 1,
                "error": result.metadata.get("error_type", "unknown"),
                "feedback": result.feedback_text[:200],
            }


# ============================================================
# LiveCodeBench evaluation
# ============================================================

def eval_lcb_task(task_id, prompt, test_cases_json, verifier):
    try:
        output = call_api(prompt)
    except Exception as e:
        return {"id": task_id, "pass": False, "error": "api_error"}

    code = verifier.extract_code(output)
    if not code:
        return {"id": task_id, "pass": False, "error": "no_code"}

    test_cases = json.loads(test_cases_json)
    for i, tc in enumerate(test_cases):
        result = verifier._execute_with_stdin(code, tc["input"])
        if not result.success:
            return {"id": task_id, "pass": False,
                    "error": result.metadata.get("error_type", "runtime"),
                    "feedback": f"tc{i}: {result.feedback_text[:150]}"}
        actual = result.metadata.get("stdout", "").strip()
        expected = tc["output"].strip()
        if actual != expected:
            return {"id": task_id, "pass": False, "error": "wrong_answer",
                    "feedback": f"tc{i}: expected {expected[:50]!r}, got {actual[:50]!r}"}

    return {"id": task_id, "pass": True, "error": "ok"}


def eval_lcb_task_with_retry(task_id, base_prompt, test_cases_json, verifier, max_retries=2):
    """Steering-like retry with error feedback for LiveCodeBench."""
    prompt = base_prompt
    test_cases = json.loads(test_cases_json)

    for attempt in range(1 + max_retries):
        try:
            output = call_api(prompt)
        except Exception as e:
            return {"id": task_id, "pass": False, "error": "api_error", "attempts": attempt + 1}

        code = verifier.extract_code(output)
        if not code:
            if attempt < max_retries:
                prompt = base_prompt + "\n\nPrevious attempt produced no valid Python code. Output ONLY a complete Python program."
                continue
            return {"id": task_id, "pass": False, "error": "no_code", "attempts": attempt + 1}

        # Test all cases
        fail_info = None
        for i, tc in enumerate(test_cases):
            result = verifier._execute_with_stdin(code, tc["input"])
            if not result.success:
                fail_info = ("runtime", result.metadata.get("error_type", "runtime"),
                             f"tc{i}: {result.feedback_text[:200]}")
                break
            actual = result.metadata.get("stdout", "").strip()
            expected = tc["output"].strip()
            if actual != expected:
                fail_info = ("wrong_answer", "wrong_answer",
                             f"tc{i}: expected {expected[:80]!r}, got {actual[:80]!r}")
                break

        if fail_info is None:
            return {"id": task_id, "pass": True, "error": "ok", "attempts": attempt + 1}

        if attempt < max_retries:
            err_type, _, err_detail = fail_info
            prompt = (
                base_prompt +
                f"\n\n## Previous attempt failed\nError type: {err_type}\nDetails: {err_detail}\n\n"
                f"Fix the error. Read from stdin and write to stdout. Output ONLY the corrected Python program."
            )
        else:
            return {
                "id": task_id, "pass": False, "error": fail_info[1],
                "feedback": fail_info[2], "attempts": attempt + 1,
            }


# ============================================================
# Concurrent runner
# ============================================================

def run_concurrent(jobs, eval_fn, label, verifier):
    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {pool.submit(eval_fn, *job, verifier): job[0] for job in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            r = f.result()
            s = "PASS" if r["pass"] else f"FAIL ({r['error']})"
            attempts = r.get("attempts", 1)
            extra = f" [{attempts} attempts]" if attempts > 1 else ""
            print(f"[{label} {i}/{len(jobs)}] {s} {r['id']}{extra}", flush=True)
            results.append(r)
    elapsed = time.time() - t0
    n = sum(1 for r in results if r["pass"])
    print(f"\n=== {label}: {n}/{len(results)} = {n/len(results)*100:.1f}% ({elapsed:.0f}s) ===\n", flush=True)
    return results


def main():
    n_bcb = int(sys.argv[1]) if len(sys.argv) > 1 else 266
    n_lcb = int(sys.argv[2]) if len(sys.argv) > 2 else 100

    verifier = CodeExecutionVerifier(timeout=15)
    all_results = {}

    # --- Load tasks ---
    bcb_tasks = load_bigcodebench(stdlib_only=True, max_tasks=n_bcb)
    lcb_tasks = load_livecodebench(max_tasks=n_lcb)
    print(f"Loaded {len(bcb_tasks)} BigCodeBench + {len(lcb_tasks)} LiveCodeBench tasks\n", flush=True)

    # --- Build job lists ---
    bcb_jobs = []
    for t in bcb_tasks:
        prompt = (f"Write a Python function called `{t.entry_point}` that does the following:\n\n"
                  f"{t.prompt}\n\nReturn ONLY the Python function code. No examples, no explanations, no markdown.")
        bcb_jobs.append((t.task_id, prompt, t.test_code))

    lcb_jobs = []
    for t in lcb_tasks:
        prompt = (f"{t.prompt}\n\nWrite a complete Python program that reads from stdin and writes to stdout. "
                  f"Return ONLY the Python code. No examples, no explanations, no markdown.")
        lcb_jobs.append((t.task_id, prompt, t.test_code))

    # ========================================
    # PHASE 1: Baseline (single shot)
    # ========================================
    print("=" * 60, flush=True)
    print("PHASE 1: BASELINE (single shot, no retry)", flush=True)
    print("=" * 60, flush=True)

    bcb_baseline = run_concurrent(bcb_jobs, eval_bcb_task, "BCB-baseline", verifier)
    lcb_baseline = run_concurrent(lcb_jobs, eval_lcb_task, "LCB-baseline", verifier)
    all_results["bcb_baseline"] = bcb_baseline
    all_results["lcb_baseline"] = lcb_baseline

    # ========================================
    # PHASE 2: With retry + error feedback (steering proxy)
    # ========================================
    print("=" * 60, flush=True)
    print("PHASE 2: WITH RETRY + ERROR FEEDBACK (max 2 retries)", flush=True)
    print("=" * 60, flush=True)

    bcb_retry = run_concurrent(bcb_jobs, eval_bcb_task_with_retry, "BCB-retry", verifier)
    lcb_retry = run_concurrent(lcb_jobs, eval_lcb_task_with_retry, "LCB-retry", verifier)
    all_results["bcb_retry"] = bcb_retry
    all_results["lcb_retry"] = lcb_retry

    # ========================================
    # Summary
    # ========================================
    Path("results").mkdir(exist_ok=True)
    with open("results/steering_experiment.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 60, flush=True)
    print("EXPERIMENT RESULTS", flush=True)
    print("=" * 60, flush=True)

    for name, res in all_results.items():
        n = sum(1 for r in res if r["pass"])
        print(f"  {name}: {n}/{len(res)} = {n/len(res)*100:.1f}%", flush=True)

    # Detailed comparison
    print("\n--- Improvement from retry ---", flush=True)
    for base_name, retry_name in [("bcb_baseline", "bcb_retry"), ("lcb_baseline", "lcb_retry")]:
        base = all_results[base_name]
        retry = all_results[retry_name]
        b = sum(1 for r in base if r["pass"]) / len(base) * 100
        r = sum(1 for r in retry if r["pass"]) / len(retry) * 100
        print(f"  {base_name}: {b:.1f}% → {retry_name}: {r:.1f}% (Δ={r-b:+.1f}%)", flush=True)

    # Show tasks fixed by retry
    print("\n--- Tasks fixed by retry ---", flush=True)
    for base_name, retry_name, label in [("bcb_baseline", "bcb_retry", "BCB"), ("lcb_baseline", "lcb_retry", "LCB")]:
        base_ids = {r["id"] for r in all_results[base_name] if not r["pass"]}
        fixed = [r for r in all_results[retry_name] if r["id"] in base_ids and r["pass"]]
        print(f"  {label}: {len(fixed)} tasks fixed by retry", flush=True)
        for r in fixed[:10]:
            print(f"    {r['id']} (attempts={r.get('attempts', '?')})", flush=True)

    # Show retry attempt distribution
    print("\n--- Retry attempt distribution ---", flush=True)
    for name in ["bcb_retry", "lcb_retry"]:
        from collections import Counter
        attempts = Counter(r.get("attempts", 1) for r in all_results[name])
        print(f"  {name}: {dict(sorted(attempts.items()))}", flush=True)

    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
