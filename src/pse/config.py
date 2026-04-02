from __future__ import annotations
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml

@dataclass
class LoraConfig:
    rank: int = 16; alpha: int = 32; dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])

@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3-8B"; dtype: str = "bfloat16"; max_seq_len: int = 2048
    inference_backend: str = "vllm"; tensor_parallel_size: int = 1
    adapter_dir: str = "adapter_checkpoints/active"
    disable_thinking: bool = False
    vllm_gpu_memory_utilization: float = 0.35
    vllm_max_loras: int = 1; vllm_enforce_eager: bool = False
    vllm_server_url: str = os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1")
    vllm_server_api_key: str = os.environ.get("VLLM_SERVER_API_KEY", "")
    vllm_server_timeout: int = 120
    vllm_server_max_workers: int = 16
    vllm_server_lora_name: str = "active-steering"

@dataclass
class TrainingConfig:
    learning_rate: float = 5e-5; micro_batch_size: int = 2; max_steps_per_update: int = 20
    trigger_threshold: int = 8; replay_mix_ratio: float = 0.3; gradient_clip: float = 1.0

@dataclass
class ReplayBufferConfig:
    max_size: int = 1000; priority_alpha: float = 0.6

@dataclass
class SelfJudgeConfig:
    score_threshold: float = 0.7; max_judge_tokens: int = 256

@dataclass
class EvolutionConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    replay_buffer: ReplayBufferConfig = field(default_factory=ReplayBufferConfig)
    self_judge: SelfJudgeConfig = field(default_factory=SelfJudgeConfig)
    rollback_on_regression: bool = True; regression_threshold: float = 0.1

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> "EvolutionConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        cfg = cls()

        model = raw.get("model", {})
        cfg.model.name = model.get("name", model.get("model_name_or_path", cfg.model.name))
        cfg.model.dtype = model.get("dtype", model.get("torch_dtype", cfg.model.dtype))
        cfg.model.max_seq_len = model.get("max_seq_len", raw.get("training", {}).get("max_seq_length", cfg.model.max_seq_len))
        cfg.model.inference_backend = model.get("inference_backend", cfg.model.inference_backend)
        cfg.model.tensor_parallel_size = model.get("tensor_parallel_size", cfg.model.tensor_parallel_size)
        cfg.model.adapter_dir = model.get(
            "adapter_dir",
            raw.get("lora", {}).get("adapter_save_dir", cfg.model.adapter_dir),
        )
        cfg.model.disable_thinking = model.get("disable_thinking", cfg.model.disable_thinking)
        cfg.model.vllm_gpu_memory_utilization = model.get("vllm_gpu_memory_utilization", cfg.model.vllm_gpu_memory_utilization)
        cfg.model.vllm_max_loras = model.get("vllm_max_loras", raw.get("lora", {}).get("max_adapters", cfg.model.vllm_max_loras))
        cfg.model.vllm_enforce_eager = model.get("vllm_enforce_eager", cfg.model.vllm_enforce_eager)
        cfg.model.vllm_server_url = model.get("vllm_server_url", cfg.model.vllm_server_url)
        cfg.model.vllm_server_api_key = model.get("vllm_server_api_key", cfg.model.vllm_server_api_key)
        cfg.model.vllm_server_timeout = model.get("vllm_server_timeout", cfg.model.vllm_server_timeout)
        cfg.model.vllm_server_max_workers = model.get("vllm_server_max_workers", cfg.model.vllm_server_max_workers)
        cfg.model.vllm_server_lora_name = model.get("vllm_server_lora_name", cfg.model.vllm_server_lora_name)

        lora = raw.get("lora", {})
        cfg.lora.rank = lora.get("rank", lora.get("r", cfg.lora.rank))
        cfg.lora.alpha = lora.get("alpha", lora.get("lora_alpha", cfg.lora.alpha))
        cfg.lora.dropout = lora.get("dropout", lora.get("lora_dropout", cfg.lora.dropout))
        cfg.lora.target_modules = list(lora.get("target_modules", cfg.lora.target_modules))

        training = raw.get("training", {})
        cfg.training.learning_rate = training.get("learning_rate", cfg.training.learning_rate)
        cfg.training.micro_batch_size = training.get(
            "micro_batch_size",
            training.get("gradient_accumulation_steps", cfg.training.micro_batch_size),
        )
        cfg.training.max_steps_per_update = training.get("max_steps_per_update", cfg.training.max_steps_per_update)
        cfg.training.trigger_threshold = training.get("trigger_threshold", cfg.training.trigger_threshold)
        cfg.training.replay_mix_ratio = training.get("replay_mix_ratio", cfg.training.replay_mix_ratio)
        cfg.training.gradient_clip = training.get("gradient_clip", training.get("max_grad_norm", cfg.training.gradient_clip))

        replay = raw.get("replay_buffer", {})
        cfg.replay_buffer.max_size = replay.get("max_size", cfg.replay_buffer.max_size)
        cfg.replay_buffer.priority_alpha = replay.get("priority_alpha", cfg.replay_buffer.priority_alpha)

        judge = raw.get("self_judge", {})
        cfg.self_judge.score_threshold = judge.get("score_threshold", cfg.self_judge.score_threshold)
        cfg.self_judge.max_judge_tokens = judge.get("max_judge_tokens", cfg.self_judge.max_judge_tokens)

        cfg.rollback_on_regression = raw.get("rollback_on_regression", cfg.rollback_on_regression)
        cfg.regression_threshold = raw.get("regression_threshold", cfg.regression_threshold)
        return cfg
