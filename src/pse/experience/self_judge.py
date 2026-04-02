from __future__ import annotations

import json
import re

from pse.experience.types import Trajectory
from pse.feedback.base import VerifierResult

PROMPT = """You are a strict judge for model outputs.

Task:
{task}

Candidate response:
{response}

Score the response from 0.0 to 1.0 using this rubric:
- correctness: does it solve the task?
- completeness: is the answer complete rather than partial?
- format: does it follow the requested output style?
- confidence: penalize evasive or obviously fabricated answers

Rules:
- Use 1.0 only when the answer is fully correct.
- Use 0.0 when the answer is wrong, missing, or off-task.
- For simple arithmetic, verify the final answer exactly.
- Output ONLY compact JSON with keys: score, success, reasoning.
"""


class SelfJudge:
    def __init__(self, model_manager=None, score_threshold=0.7, max_tokens=256):
        self._mm = model_manager
        self._threshold = score_threshold
        self._max_tokens = max_tokens

    def score_response(self, task: str, response: str) -> VerifierResult:
        if self._mm is None:
            return VerifierResult(False, 0.0, "No judge model configured")
        prompt = PROMPT.format(task=task.strip(), response=response.strip())
        try:
            raw = self._mm.generate(prompt, max_new_tokens=self._max_tokens, temperature=0.0)
        except Exception as exc:
            return VerifierResult(False, 0.0, f"Judge error: {exc}")
        return self._parse(raw)

    def filter_quality(self, trajectories: list[Trajectory]) -> list[Trajectory]:
        good = []
        for t in trajectories:
            if t.judge_score is None:
                judged = self.score_response(t.prompt, t.response)
                t.judge_score = judged.score
                t.feedback = judged.feedback_text
                t.is_success = judged.success
            elif t.judge_score < self._threshold:
                t.is_success = False
            else:
                t.is_success = True
            if t.is_success:
                good.append(t)
        return good

    def _parse(self, text: str) -> VerifierResult:
        payload = _extract_json_dict(text)
        if payload is not None:
            try:
                score = float(payload.get("score", 0.0))
                success = bool(payload.get("success", score >= self._threshold))
                reasoning = str(payload.get("reasoning", ""))[:400]
                if score < self._threshold:
                    success = False
                return VerifierResult(success, score, reasoning)
            except Exception:
                pass

        score_match = re.search(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)', text)
        success_match = re.search(r'"success"\s*:\s*(true|false)', text, re.IGNORECASE)
        score = float(score_match.group(1)) if score_match else 0.0
        success = (success_match.group(1).lower() == "true") if success_match else score >= self._threshold
        if score < self._threshold:
            success = False
        return VerifierResult(success, score, (text or "").strip()[:400] or "Judge parse failed")


def _extract_json_dict(text: str) -> dict | None:
    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None
