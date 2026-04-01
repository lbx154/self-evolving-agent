from __future__ import annotations
import uuid
from dataclasses import dataclass, field

@dataclass
class Trajectory:
    prompt: str; response: str; feedback: str = ""
    judge_score: float | None = None; is_success: bool = False
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

@dataclass
class Experience:
    trajectory_id: str; prompt: str; chosen_response: str
    source: str = "live"; judge_score: float = 0.0
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
