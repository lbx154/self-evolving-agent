from __future__ import annotations

import json
import re

from pse.feedback.base import Verifier, VerifierResult

PROMPT = """You are evaluating a candidate answer.

Task:
{task}

Candidate answer:
{output}

Rate whether the candidate answer solves the task correctly.
- Use score 1.0 only if it is fully correct.
- Use score 0.0 if it is wrong, missing, or evasive.
- For arithmetic questions, verify the numeric answer exactly.
Output ONLY compact JSON with keys score, success, reasoning.
"""


class LocalSelfJudgeVerifier(Verifier):
    def __init__(self, model_manager, threshold: float = 0.7, max_tokens: int = 256):
        self._mm = model_manager
        self.threshold = threshold
        self.max_tokens = max_tokens

    def verify(self, task: str, output: str) -> VerifierResult:
        judge_prompt = PROMPT.format(task=task.strip(), output=output.strip())
        try:
            raw = self._mm.generate(judge_prompt, max_new_tokens=self.max_tokens, temperature=0.0)
        except Exception as exc:
            return VerifierResult(False, 0.0, f"Judge error: {exc}")
        return self._parse(raw)

    def _parse(self, text: str) -> VerifierResult:
        payload = _extract_json_object(text)
        if payload is not None:
            try:
                score = float(payload.get("score", 0.0))
                success = bool(payload.get("success", score >= self.threshold))
                reasoning = str(payload.get("reasoning", ""))[:400]
                if score < self.threshold:
                    success = False
                return VerifierResult(success, score, reasoning)
            except Exception:
                pass

        score_match = re.search(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)', text)
        success_match = re.search(r'"success"\s*:\s*(true|false)', text, re.IGNORECASE)
        score = float(score_match.group(1)) if score_match else 0.0
        success = (success_match.group(1).lower() == "true") if success_match else score >= self.threshold
        if score < self.threshold:
            success = False
        return VerifierResult(success, score, text.strip()[:400] or "Judge parse failed")


def _extract_json_object(text: str) -> dict | None:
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
