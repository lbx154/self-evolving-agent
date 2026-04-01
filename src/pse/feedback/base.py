from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

@dataclass
class VerifierResult:
    success: bool; score: float; feedback_text: str
    metadata: dict[str, Any] = field(default_factory=dict)

class Verifier(ABC):
    @abstractmethod
    def verify(self, task: str, output: str) -> VerifierResult: ...
