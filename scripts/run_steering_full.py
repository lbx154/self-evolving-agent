#!/usr/bin/env python3
"""Full steering module experiment: train Qwen3-8B LoRA as prompt rewriter.

Phase 1: Collect training data (successful rewrites via API retry)
Phase 2: Train steering module LoRA on successful episodes
Phase 3: Evaluate: steering module rewrites → API generates → verify
Phase 4: Compare baseline vs steering vs oracle-retry
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

_src = Path(__file__).resolve().parent.parent / "src" / "pse" / "config.py"
if not _src.exists():
    raise FileNotFoundError(f"Expected project source tree at {_src}")

from dataset_loader import load_bigcodebench, load_livecodebench
from pse.runtime.closed_api_agent import _build_responses_url
from verifier import CodeExecutionVerifier

API_BASE = os.environ.get("API_BASE", "https://ai4m6.openai.azure.com/openai/v1")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "gpt-5.4-6")
MAX_OUTPUT_TOKENS = 66666
API_TIMEOUT = 120
CONCURRENCY = 80
RESPONSES_URL = _build_responses_url(API_BASE)


def call_api(prompt: str) -> str:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    resp = requests.post(
        RESPONSES_URL,
        headers=headers,
        json={"model": MODEL, "input": prompt, "stream": False, "max_output_tokens": MAX_OUTPUT_TOKENS},
        timeout=API_TIMEOUT,
    )
    resp.raise_for_status()
    for item in resp.json().get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") == "output_text" and "text" in c:
                    return c["text"]
                if "text" in c:
                    return c["text"]
    return ""


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


class SnapshotVLLMModelManager:
    def __init__(
        self,
        model_path: str,
        max_seq_len: int,
        gpu_memory_utilization: float,
        enforce_eager: bool,
        dtype: str = "bfloat16",
    ):
        from vllm import LLM, SamplingParams

        self._lock = threading.Lock()
        self._sampling_params_cls = SamplingParams
        print(f"Loading merged vLLM evaluation engine from {model_path}", flush=True)
        self._engine = LLM(
            model=model_path,
            tokenizer=model_path,
            trust_remote_code=True,
            tensor_parallel_size=1,
            dtype=dtype,
            max_model_len=max_seq_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
        )
        print("Merged vLLM evaluation engine ready", flush=True)

    def generate_batch(self, prompts: list[str], max_new_tokens: int = 512, **kw) -> list[str]:
        if not prompts:
            return []
        with self._lock:
            sampling_kw = dict(kw)
            sampling_kw.pop("do_sample", None)
            temperature = sampling_kw.pop("temperature", 0.0)
            sampling = self._sampling_params_cls(
                max_tokens=max_new_tokens,
                temperature=temperature,
                **sampling_kw,
            )
            outputs = self._engine.generate(
                prompts,
                sampling_params=sampling,
                use_tqdm=False,
            )
        return [o.outputs[0].text if o.outputs else "" for o in outputs]

    def generate(self, prompt: str, max_new_tokens: int = 512, **kw) -> str:
        return self.generate_batch([prompt], max_new_tokens=max_new_tokens, **kw)[0]


def _export_merged_snapshot(args, checkpoint_dir: Path) -> Path:
    adapter_dir = checkpoint_dir / "adapter"
    adapter_weights = adapter_dir / "adapter_model.safetensors"
    if not adapter_weights.exists():
        raise FileNotFoundError(f"Missing adapter weights at {adapter_weights}")

    merged_dir = checkpoint_dir / "merged_vllm_model"
    merged_config = merged_dir / "config.json"
    if merged_config.exists() and merged_config.stat().st_mtime_ns >= adapter_weights.stat().st_mtime_ns:
        print(f"Reusing merged steering snapshot at {merged_dir}", flush=True)
        return merged_dir

    print(f"Exporting merged steering snapshot to {merged_dir}", flush=True)
    tmp_dir = checkpoint_dir / "merged_vllm_model.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.steering_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.steering_model,
        torch_dtype=getattr(torch, "bfloat16"),
        device_map="auto",
        trust_remote_code=True,
    )
    merged_model = PeftModel.from_pretrained(
        base_model,
        str(adapter_dir),
        is_trainable=False,
    ).merge_and_unload()
    merged_model.save_pretrained(str(tmp_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(tmp_dir))

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    tmp_dir.rename(merged_dir)

    del merged_model
    del base_model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Merged steering snapshot exported to {merged_dir}", flush=True)
    return merged_dir


def build_eval_only_steering(args, checkpoint_dir: Path):
    from pse.steering.module import SteeringModule

    merged_dir = _export_merged_snapshot(args, checkpoint_dir)
    mm = SnapshotVLLMModelManager(
        model_path=str(merged_dir),
        max_seq_len=args.steering_max_seq_len,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        enforce_eager=args.vllm_enforce_eager,
    )
    return SteeringModule(mm, max_new_tokens=args.steering_max_new_tokens)


def _restart_in_eval_only(checkpoint_dir: Path):
    print(f"Restarting in eval-only mode from {checkpoint_dir}", flush=True)
    argv = [sys.executable, str(Path(__file__).resolve())]
    skip_next = False
    for token in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if token == "--checkpoint-dir":
            skip_next = True
            continue
        if token == "--eval-only":
            continue
        argv.append(token)
    argv.extend(["--eval-only", "--checkpoint-dir", str(checkpoint_dir)])
    os.execvpe(sys.executable, argv, os.environ.copy())


# ============================================================
# Phase 1: Collect training data
# ============================================================

def collect_training_episode(task_id, task_prompt, test_info, verifier, is_lcb=False):
    """Try to solve a task with retry. If eventually successful, return the
    successful (observation, rewritten_prompt) pair as training data."""
    base_prompt = task_prompt
    prompt = base_prompt
    episodes = []

    for attempt in range(3):
        try:
            output = call_api(prompt)
        except:
            return None

        code = verifier.extract_code(output)
        if not code:
            prompt = base_prompt + "\n\nOutput ONLY valid Python code. No explanations."
            continue

        # Verify
        if is_lcb:
            test_cases = json.loads(test_info)
            success = True
            err_detail = ""
            for i, tc in enumerate(test_cases):
                result = verifier._execute_with_stdin(code, tc["input"])
                if not result.success:
                    success = False
                    err_detail = f"tc{i}: {result.feedback_text[:200]}"
                    break
                actual = result.metadata.get("stdout", "").strip()
                if actual != tc["output"].strip():
                    success = False
                    err_detail = f"tc{i}: expected {tc['output'].strip()[:60]!r}, got {actual[:60]!r}"
                    break
        else:
            result = verifier._execute(code + "\n\n" + test_info)
            success = result.success
            err_detail = result.feedback_text[:200] if not success else ""

        episodes.append({
            "observation": {
                "task": task_prompt,
                "last_prompt": prompt[:500] if attempt > 0 else "",
                "last_output": output[:300] if attempt > 0 else "",
                "verifier_feedback": err_detail if attempt > 0 else "",
            },
            "rewritten_prompt": prompt,
            "success": success,
            "attempt": attempt,
        })

        if success:
            # Return ALL episodes including the successful one
            return {"task_id": task_id, "episodes": episodes, "final_attempt": attempt}

        # Build retry prompt
        prompt = (
            base_prompt +
            f"\n\n## Previous attempt failed\nError: {err_detail}\n\n"
            f"Fix the error. {'Read from stdin and write to stdout. ' if is_lcb else ''}"
            f"Output ONLY the corrected Python code."
        )

    return None  # All attempts failed


def phase1_collect(bcb_train, lcb_train, verifier):
    """Collect successful episodes for training."""
    print("=" * 60, flush=True)
    print("PHASE 1: Collecting training data", flush=True)
    print("=" * 60, flush=True)

    training_data = []

    # BCB training tasks
    bcb_jobs = []
    for t in bcb_train:
        prompt = (f"Write a Python function called `{t.entry_point}` that does the following:\n\n"
                  f"{t.prompt}\n\nReturn ONLY the Python function code.")
        bcb_jobs.append((t.task_id, prompt, t.test_code, False))

    # LCB training tasks
    lcb_jobs = []
    for t in lcb_train:
        prompt = (f"{t.prompt}\n\nWrite a complete Python program that reads from stdin and writes to stdout. "
                  f"Return ONLY the Python code.")
        lcb_jobs.append((t.task_id, prompt, t.test_code, True))

    all_jobs = bcb_jobs + lcb_jobs
    print(f"Collecting from {len(bcb_jobs)} BCB + {len(lcb_jobs)} LCB tasks", flush=True)

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {
            pool.submit(collect_training_episode, tid, prompt, test, verifier, is_lcb): tid
            for tid, prompt, test, is_lcb in all_jobs
        }
        for i, f in enumerate(as_completed(futures), 1):
            result = f.result()
            if result:
                training_data.append(result)
                n_ep = len(result["episodes"])
                print(f"[collect {i}/{len(all_jobs)}] OK {result['task_id']} ({n_ep} episodes, solved at attempt {result['final_attempt']})", flush=True)
            else:
                print(f"[collect {i}/{len(all_jobs)}] FAIL", flush=True)

    print(f"\nCollected {len(training_data)} successful tasks, "
          f"{sum(len(d['episodes']) for d in training_data)} total episodes", flush=True)
    return training_data


# ============================================================
# Phase 2: Train steering module
# ============================================================

def phase2_train(training_data, task_prompt_by_id, output_dir, args):
    """Train Qwen3-8B LoRA on successful episodes."""
    print("\n" + "=" * 60, flush=True)
    print("PHASE 2: Training steering module", flush=True)
    print("=" * 60, flush=True)

    from pse.config import EvolutionConfig
    from pse.evolution.loop import EvolutionLoop
    from pse.experience.types import Trajectory
    from pse.steering.module import build_rewrite_prompt
    from pse.steering.schema import SteeringObservation

    config = EvolutionConfig()
    config.model.name = args.steering_model
    config.model.max_seq_len = args.steering_max_seq_len
    config.model.adapter_dir = str(Path(output_dir) / "adapters")
    config.model.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization
    config.model.vllm_enforce_eager = args.vllm_enforce_eager
    config.training.trigger_threshold = 4
    config.training.max_steps_per_update = args.max_steps_per_update
    config.training.micro_batch_size = args.micro_batch_size
    config.training.learning_rate = args.learning_rate
    config.training.replay_mix_ratio = 0.3
    config.rollback_on_regression = False

    evo = EvolutionLoop(config)
    evo.initialize()
    print(f"Initialized dual-engine model manager ({evo.model_manager.inference_backend})", flush=True)

    # Build training pairs from successful episodes
    # For each successful task, the last episode's rewritten_prompt is the "good" prompt
    n_recorded = 0
    for task_data in training_data:
        for ep in task_data["episodes"]:
            if ep["success"]:
                # Training pair: (observation description) → (successful rewritten prompt)
                obs_text = build_rewrite_prompt(
                    SteeringObservation(
                        task=task_prompt_by_id.get(task_data["task_id"], ep["observation"]["task"]),
                        last_prompt=ep["observation"].get("last_prompt", ""),
                        last_output=ep["observation"].get("last_output", ""),
                        verifier_feedback=ep["observation"].get("verifier_feedback", ""),
                    )
                )

                traj = Trajectory(
                    prompt=obs_text,
                    response=ep["rewritten_prompt"],
                    judge_score=1.0,
                    is_success=True,
                )
                evo.collector.record(traj)
                evo.replay_buffer.add(
                    __import__("pse.experience.types", fromlist=["Experience"]).Experience(
                        trajectory_id=traj.id,
                        prompt=obs_text,
                        chosen_response=ep["rewritten_prompt"],
                        judge_score=1.0,
                    )
                )
                n_recorded += 1

    print(f"Recorded {n_recorded} training pairs", flush=True)

    # Run multiple evolution steps
    n_steps = args.evolution_steps
    for step in range(n_steps):
        stats = evo.force_evolution_step()
        print(f"Evolution step {step+1}: {stats}", flush=True)

    # Save checkpoint
    ckpt_path = Path(output_dir) / "steering_checkpoint"
    evo.save_checkpoint(str(ckpt_path))
    print(f"Checkpoint saved to {ckpt_path}", flush=True)

    return evo


# ============================================================
# Phase 3: Evaluate with steering module
# ============================================================

def eval_with_steering(task_id, task_prompt, test_info, verifier, steering_module, is_lcb=False, max_retries=2):
    """Use trained steering module to rewrite prompt, then call API."""
    from pse.steering.schema import SteeringObservation

    obs = SteeringObservation(task=task_prompt)

    for attempt in range(1 + max_retries):
        # Steering module rewrites the prompt
        action = steering_module.rewrite(obs)
        rewritten = action.rewritten_prompt

        # Call API with rewritten prompt
        try:
            output = call_api(rewritten)
        except:
            return {"id": task_id, "pass": False, "error": "api_error", "attempts": attempt + 1}

        code = verifier.extract_code(output)
        if not code:
            obs = SteeringObservation(
                task=task_prompt,
                last_prompt=rewritten[:300],
                last_output="[no code extracted]",
                verifier_feedback="Output contained no valid Python code.",
            )
            continue

        # Verify
        if is_lcb:
            test_cases = json.loads(test_info)
            success = True
            err_detail = ""
            for i, tc in enumerate(test_cases):
                result = verifier._execute_with_stdin(code, tc["input"])
                if not result.success:
                    success = False
                    err_detail = f"tc{i}: {result.feedback_text[:150]}"
                    break
                actual = result.metadata.get("stdout", "").strip()
                if actual != tc["output"].strip():
                    success = False
                    err_detail = f"tc{i}: expected {tc['output'].strip()[:50]!r}, got {actual[:50]!r}"
                    break
        else:
            result = verifier._execute(code + "\n\n" + test_info)
            success = result.success
            err_detail = result.feedback_text[:200] if not success else ""

        if success:
            return {"id": task_id, "pass": True, "error": "ok", "attempts": attempt + 1}

        # Update observation for next retry
        obs = SteeringObservation(
            task=task_prompt,
            last_prompt=rewritten[:300],
            last_output=output[:300],
            verifier_feedback=err_detail,
        )

    return {"id": task_id, "pass": False, "error": "exhausted", "attempts": 1 + max_retries}


def _verify_candidate(output: str, test_info: str, verifier, is_lcb: bool):
    code = verifier.extract_code(output)
    if not code:
        return False, "Output contained no valid Python code.", output

    if is_lcb:
        test_cases = json.loads(test_info)
        for i, tc in enumerate(test_cases):
            result = verifier._execute_with_stdin(code, tc["input"])
            if not result.success:
                return False, f"tc{i}: {result.feedback_text[:150]}", output
            actual = result.metadata.get("stdout", "").strip()
            if actual != tc["output"].strip():
                return False, f"tc{i}: expected {tc['output'].strip()[:50]!r}, got {actual[:50]!r}", output
        return True, "", output

    result = verifier._execute(code + "\n\n" + test_info)
    if result.success:
        return True, "", output
    return False, result.feedback_text[:200], output


def _call_api_and_verify(item, rewritten_prompt, verifier, is_lcb):
    try:
        output = call_api(rewritten_prompt)
    except Exception as exc:
        return {"id": item["id"], "pass": False, "error": f"api_error: {exc}", "attempt": item["attempt"], "rewritten_prompt": rewritten_prompt, "output": ""}

    success, err_detail, full_output = _verify_candidate(output, item["test_info"], verifier, is_lcb)
    return {
        "id": item["id"],
        "pass": success,
        "error": "ok" if success else err_detail or "verification_failed",
        "attempt": item["attempt"],
        "rewritten_prompt": rewritten_prompt,
        "output": full_output,
    }


def _run_steering_dataset(tasks, verifier, steering, args, label: str, is_lcb: bool):
    from pse.steering.schema import SteeringObservation

    pending = []
    results = []
    for t in tasks:
        if is_lcb:
            prompt = (f"{t.prompt}\n\nWrite a complete Python program that reads from stdin and writes to stdout. "
                      f"Return ONLY the Python code.")
        else:
            prompt = (f"Write a Python function called `{t.entry_point}` that does the following:\n\n"
                      f"{t.prompt}\n\nReturn ONLY the Python function code.")
        pending.append({
            "id": t.task_id,
            "task_prompt": prompt,
            "test_info": t.test_code,
            "attempt": 0,
            "obs": SteeringObservation(task=prompt),
            "history": [],
        })

    total = len(pending)
    for attempt in range(args.steering_retries + 1):
        if not pending:
            break

        print(f"[{label}] attempt {attempt + 1}: rewriting {len(pending)} prompts in batches of {args.steering_batch_size}", flush=True)
        actions = []
        for batch in chunked(pending, args.steering_batch_size):
            batch_actions = steering.rewrite_batch([item["obs"] for item in batch])
            actions.extend(batch_actions)
        print(f"[{label}] rewrite batch complete; dispatching {len(actions)} API requests with concurrency={CONCURRENCY}", flush=True)

        next_pending = []
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            futures = {
                pool.submit(_call_api_and_verify, item, action.rewritten_prompt, verifier, is_lcb): item
                for item, action in zip(pending, actions, strict=False)
            }
            for i, future in enumerate(as_completed(futures), 1):
                item = futures[future]
                res = future.result()
                attempt_count = item["attempt"] + 1
                history = list(item["history"])
                history.append({
                    "attempt": attempt_count,
                    "rewritten_prompt": res["rewritten_prompt"],
                    "error": res["error"],
                    "pass": res["pass"],
                    "output_excerpt": res["output"][:800],
                })
                if res["pass"]:
                    print(f"[{label} {len(results) + 1}/{total}] PASS {item['id']} [{attempt_count} attempts]", flush=True)
                    results.append({
                        "id": item["id"],
                        "pass": True,
                        "error": "ok",
                        "attempts": attempt_count,
                        "task_prompt": item["task_prompt"],
                        "history": history,
                    })
                    continue

                final_attempt = attempt >= args.steering_retries
                if final_attempt:
                    print(f"[{label} {len(results) + 1}/{total}] FAIL ({res['error']}) {item['id']} [{attempt_count} attempts]", flush=True)
                    results.append({
                        "id": item["id"],
                        "pass": False,
                        "error": res["error"],
                        "attempts": attempt_count,
                        "task_prompt": item["task_prompt"],
                        "history": history,
                    })
                    continue

                next_pending.append({
                    "id": item["id"],
                    "task_prompt": item["task_prompt"],
                    "test_info": item["test_info"],
                    "attempt": attempt_count,
                    "obs": SteeringObservation(
                        task=item["task_prompt"],
                        last_prompt=res["rewritten_prompt"][:300],
                        last_output=res["output"][:300],
                        verifier_feedback=res["error"][:200],
                    ),
                    "history": history,
                })
                print(f"[{label} retry] {item['id']} scheduled for attempt {attempt_count + 1}: {res['error'][:120]}", flush=True)

        pending = next_pending

    n = sum(1 for r in results if r["pass"])
    print(f"\n=== {label}: {n}/{len(results)} = {n/len(results)*100:.1f}% ===\n", flush=True)
    return sorted(results, key=lambda x: x["id"])


def phase3_eval(steering, bcb_test, lcb_test, verifier, args):
    """Evaluate trained steering module."""
    print("\n" + "=" * 60, flush=True)
    print("PHASE 3: Evaluating steering module", flush=True)
    print("=" * 60, flush=True)

    results = {}

    print(f"Evaluating {len(bcb_test)} BCB test tasks...", flush=True)
    bcb_results = _run_steering_dataset(bcb_test, verifier, steering, args, "BCB-steering", is_lcb=False)
    results["bcb_steering"] = bcb_results

    print(f"Evaluating {len(lcb_test)} LCB test tasks...", flush=True)
    lcb_results = _run_steering_dataset(lcb_test, verifier, steering, args, "LCB-steering", is_lcb=True)
    results["lcb_steering"] = lcb_results

    return results


# ============================================================
# Main
# ============================================================

def main():
    global API_BASE, MODEL, CONCURRENCY, MAX_OUTPUT_TOKENS, API_TIMEOUT, RESPONSES_URL
    parser = argparse.ArgumentParser(description="Run a real steering evaluation with a Qwen steering module and a closed API model.")
    parser.add_argument("--train-bcb", type=int, default=20)
    parser.add_argument("--train-lcb", type=int, default=20)
    parser.add_argument("--test-bcb", type=int, default=10)
    parser.add_argument("--test-lcb", type=int, default=10)
    parser.add_argument("--api-base", default=API_BASE)
    parser.add_argument("--api-model", default=MODEL)
    parser.add_argument("--steering-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--output-dir", default="results/steering_real_qwen3_8b")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--verifier-timeout", type=int, default=15)
    parser.add_argument("--api-timeout", type=int, default=120)
    parser.add_argument("--max-output-tokens", type=int, default=MAX_OUTPUT_TOKENS)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.38)
    parser.add_argument("--vllm-enforce-eager", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--max-steps-per-update", type=int, default=50)
    parser.add_argument("--evolution-steps", type=int, default=3)
    parser.add_argument("--steering-max-seq-len", type=int, default=1024)
    parser.add_argument("--steering-max-new-tokens", type=int, default=128)
    parser.add_argument("--steering-retries", type=int, default=2)
    parser.add_argument("--steering-batch-size", type=int, default=12)
    parser.add_argument("--eval-only", action="store_true", help="Skip collection/training and load an existing checkpoint for evaluation.")
    parser.add_argument("--checkpoint-dir", default="", help="Checkpoint directory to load when --eval-only is set. Defaults to <output-dir>/steering_checkpoint.")
    args = parser.parse_args()

    API_BASE = args.api_base
    MODEL = args.api_model
    CONCURRENCY = args.concurrency
    MAX_OUTPUT_TOKENS = args.max_output_tokens
    API_TIMEOUT = args.api_timeout
    RESPONSES_URL = _build_responses_url(API_BASE)

    if not API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set in the environment.")

    verifier = CodeExecutionVerifier(timeout=args.verifier_timeout)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and split datasets
    bcb_all = load_bigcodebench(stdlib_only=True, max_tasks=args.train_bcb + args.test_bcb)
    lcb_all = load_livecodebench(max_tasks=args.train_lcb + args.test_lcb)

    # Split: first N for training, rest for test
    bcb_train = bcb_all[:min(args.train_bcb, len(bcb_all))]
    bcb_test = bcb_all[min(args.train_bcb, len(bcb_all)):min(args.train_bcb + args.test_bcb, len(bcb_all))]
    lcb_train = lcb_all[:min(args.train_lcb, len(lcb_all))]
    lcb_test = lcb_all[min(args.train_lcb, len(lcb_all)):min(args.train_lcb + args.test_lcb, len(lcb_all))]
    train_task_prompt_by_id = {
        t.task_id: (
            f"Write a Python function called `{t.entry_point}` that does the following:\n\n"
            f"{t.prompt}\n\nReturn ONLY the Python function code."
        )
        for t in bcb_train
    }
    train_task_prompt_by_id.update({
        t.task_id: (
            f"{t.prompt}\n\nWrite a complete Python program that reads from stdin and writes to stdout. "
            f"Return ONLY the Python code."
        )
        for t in lcb_train
    })

    print(f"BCB: {len(bcb_train)} train + {len(bcb_test)} test", flush=True)
    print(f"LCB: {len(lcb_train)} train + {len(lcb_test)} test", flush=True)
    print(f"Closed model API: {MODEL}", flush=True)
    print(f"Steering model: {args.steering_model}", flush=True)
    print(f"Responses endpoint: {RESPONSES_URL}", flush=True)
    print(f"Concurrency: {CONCURRENCY}", flush=True)

    if args.eval_only:
        checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else output_dir / "steering_checkpoint"
        print(f"Loading steering checkpoint from {checkpoint_dir}", flush=True)
        steering = build_eval_only_steering(args, checkpoint_dir)
    else:
        # Phase 1: Collect training data (or load from cache)
        td_path = output_dir / f"training_data_bcb{len(bcb_train)}_lcb{len(lcb_train)}.json"
        if td_path.exists():
            print(f"Loading cached training data from {td_path}", flush=True)
            with open(td_path) as f:
                training_data = json.load(f)
            print(f"Loaded {len(training_data)} tasks", flush=True)
        else:
            training_data = phase1_collect(bcb_train, lcb_train, verifier)
            with open(td_path, "w") as f:
                json.dump(training_data, f, indent=2)

        # Phase 2: Train steering module
        phase2_train(training_data, train_task_prompt_by_id, str(output_dir), args)
        _restart_in_eval_only(output_dir / "steering_checkpoint")

    # Phase 3: Evaluate
    steering_results = phase3_eval(steering, bcb_test, lcb_test, verifier, args)

    # Phase 4: Also run baseline on test set for fair comparison
    print("\n" + "=" * 60, flush=True)
    print("PHASE 4: Baseline on test set (for fair comparison)", flush=True)
    print("=" * 60, flush=True)

    # ... baseline on same test set
    import run_experiment
    from run_experiment import eval_bcb_task, eval_bcb_task_with_retry, eval_lcb_task, eval_lcb_task_with_retry, run_concurrent
    run_experiment.API_BASE = API_BASE
    run_experiment.API_KEY = API_KEY
    run_experiment.MODEL = MODEL
    run_experiment.CONCURRENCY = CONCURRENCY
    run_experiment.MAX_OUTPUT_TOKENS = MAX_OUTPUT_TOKENS
    run_experiment.TIMEOUT = API_TIMEOUT
    bcb_test_jobs = [(t.task_id,
                      f"Write a Python function called `{t.entry_point}` that does the following:\n\n{t.prompt}\n\nReturn ONLY the Python function code.",
                      t.test_code) for t in bcb_test]
    lcb_test_jobs = [(t.task_id,
                      f"{t.prompt}\n\nWrite a complete Python program that reads from stdin and writes to stdout. Return ONLY the Python code.",
                      t.test_code) for t in lcb_test]

    bcb_base = run_concurrent(bcb_test_jobs, eval_bcb_task, "BCB-test-baseline", verifier)
    lcb_base = run_concurrent(lcb_test_jobs, eval_lcb_task, "LCB-test-baseline", verifier)
    bcb_retry = run_concurrent(bcb_test_jobs, eval_bcb_task_with_retry, "BCB-test-retry", verifier)
    lcb_retry = run_concurrent(lcb_test_jobs, eval_lcb_task_with_retry, "LCB-test-retry", verifier)

    # Final summary
    all_res = {
        "bcb_test_baseline": bcb_base,
        "lcb_test_baseline": lcb_base,
        "bcb_test_retry": bcb_retry,
        "lcb_test_retry": lcb_retry,
        **steering_results,
    }

    with open(output_dir / "full_results.json", "w") as f:
        json.dump(all_res, f, indent=2)

    print("\n" + "=" * 60, flush=True)
    print("FINAL RESULTS", flush=True)
    print("=" * 60, flush=True)
    for name, res in all_res.items():
        n = sum(1 for r in res if r["pass"])
        print(f"  {name}: {n}/{len(res)} = {n/len(res)*100:.1f}%", flush=True)

    print("\n--- Steering improvement ---", flush=True)
    summary = {}
    for base, retry, steer in [
        ("bcb_test_baseline", "bcb_test_retry", "bcb_steering"),
        ("lcb_test_baseline", "lcb_test_retry", "lcb_steering"),
    ]:
        if base in all_res and steer in all_res:
            b = sum(1 for r in all_res[base] if r["pass"]) / len(all_res[base]) * 100
            r = sum(1 for r in all_res[retry] if r["pass"]) / len(all_res[retry]) * 100
            s = sum(1 for r in all_res[steer] if r["pass"]) / len(all_res[steer]) * 100
            summary[steer] = {"baseline": b, "retry": r, "steering": s, "delta_vs_baseline": s - b, "delta_vs_retry": s - r}
            print(f"  {base}: {b:.1f}% | {retry}: {r:.1f}% | {steer}: {s:.1f}% (Δvs base={s-b:+.1f}%, Δvs retry={s-r:+.1f}%)", flush=True)

    with open(output_dir / "summary.json", "w") as f:
        json.dump({
            "api_model": MODEL,
            "steering_model": args.steering_model,
            "train_bcb": len(bcb_train),
            "train_lcb": len(lcb_train),
            "test_bcb": len(bcb_test),
            "test_lcb": len(lcb_test),
            "summary": summary,
        }, f, indent=2)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
