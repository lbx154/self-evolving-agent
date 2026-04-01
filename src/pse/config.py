from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class LoraConfig:
    rank: int = 16; alpha: int = 32; dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])

@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3-8B"; dtype: str = "bfloat16"; max_seq_len: int = 2048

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
