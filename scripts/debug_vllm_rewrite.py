#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pse.config import EvolutionConfig
from pse.evolution.loop import EvolutionLoop
from pse.steering.schema import SteeringObservation


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--adapter-dir", default="")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.38)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--prompt-count", type=int, default=2)
    p.add_argument(
        "--mode",
        choices=["manager", "vllm-base", "vllm-lora", "all"],
        default="all",
    )
    return p


def build_prompts(n: int) -> list[str]:
    obs = SteeringObservation(
        task="Write a Python function called `two_sum` that returns the sum of two integers. Return ONLY the Python function code."
    )
    tmpl = (
        "You are a prompt rewriting assistant. Improve the coding prompt so a powerful AI produces correct Python code.\n\n"
        "## Task\n{task}\n\n## Previous Attempt\n{prev}\n\n"
        "Write an improved prompt. Output ONLY the improved prompt."
    )
    prev = "(First attempt)"
    return [tmpl.format(task=obs.task, prev=prev) for _ in range(n)]


def main() -> int:
    args = build_parser().parse_args()

    cfg = EvolutionConfig()
    cfg.model.name = args.model
    cfg.model.max_seq_len = args.max_seq_len
    cfg.model.adapter_dir = args.adapter_dir or str(Path(args.checkpoint).parent / "adapters_debug")
    cfg.model.vllm_gpu_memory_utilization = args.gpu_memory_utilization
    cfg.model.vllm_enforce_eager = args.enforce_eager

    t0 = time.perf_counter()
    evo = EvolutionLoop(cfg)
    evo.initialize()
    print(f"init_sec={time.perf_counter() - t0:.2f}", flush=True)

    t1 = time.perf_counter()
    evo.load_checkpoint(args.checkpoint)
    print(f"load_checkpoint_sec={time.perf_counter() - t1:.2f}", flush=True)

    mm = evo.model_manager
    prompts = build_prompts(args.prompt_count)
    sampling = mm._sampling_params_cls(max_tokens=args.max_new_tokens, temperature=0.0)

    def run_case(name: str, fn):
        start = time.perf_counter()
        outputs = fn()
        elapsed = time.perf_counter() - start
        preview = outputs[0][:200].replace("\n", "\\n") if outputs else ""
        print(f"{name}_sec={elapsed:.2f}", flush=True)
        print(f"{name}_preview={preview}", flush=True)

    if args.mode in {"vllm-base", "all"}:
        run_case(
            "vllm_base",
            lambda: [
                o.outputs[0].text if o.outputs else ""
                for o in mm._inference_engine.generate(
                    prompts,
                    sampling_params=sampling,
                    use_tqdm=False,
                )
            ],
        )

    if args.mode in {"vllm-lora", "all"}:
        run_case(
            "vllm_lora",
            lambda: [
                o.outputs[0].text if o.outputs else ""
                for o in mm._inference_engine.generate(
                    prompts,
                    sampling_params=sampling,
                    use_tqdm=False,
                    lora_request=mm.hot_swapper.build_vllm_request(),
                )
            ],
        )

    if args.mode in {"manager", "all"}:
        run_case(
            "manager",
            lambda: mm.generate_batch(prompts, max_new_tokens=args.max_new_tokens),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
