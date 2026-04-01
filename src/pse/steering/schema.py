from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

@dataclass
class SteeringObservation:
    task: str; last_prompt: str = ""; last_output: str = ""; verifier_feedback: str = ""

@dataclass
class SteeringAction:
    rewritten_prompt: str

@dataclass
class SteeringEpisode:
    observation: SteeringObservation; action: SteeringAction
    success: bool; score: float; feedback_text: str
    metadata: dict[str, Any] = field(default_factory=dict)
