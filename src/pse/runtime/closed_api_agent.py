from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import requests
from pse.experience.collector import ExperienceCollector
from pse.experience.replay_buffer import ReplayBuffer
from pse.experience.types import Experience, Trajectory
from pse.feedback.base import Verifier, VerifierResult
from pse.steering.module import SteeringModule
from pse.steering.schema import SteeringAction, SteeringEpisode, SteeringObservation
from pse.utils.logging import get_logger
log = get_logger("agent")

class ClosedAPIAgent:
    def __init__(self, api_base: str, api_key: str, model: str, steering: SteeringModule, verifier: Verifier,
                 collector: ExperienceCollector, replay_buffer: ReplayBuffer, max_retries: int = 1):
        self.api_base = api_base.rstrip("/"); self.api_key = api_key; self.model = model
        self.steering = steering; self.verifier = verifier
        self.collector = collector; self.replay_buffer = replay_buffer; self.max_retries = max_retries

    def solve(self, task: str, test_code: str | None = None, max_api_tokens: int = 4096) -> dict[str, Any]:
        obs = SteeringObservation(task=task); episodes = []; api_output = ""; result = VerifierResult(False, 0.0, "")
        for attempt in range(1 + self.max_retries):
            action = self.steering.rewrite(obs)
            api_output = self._call_api(action.rewritten_prompt, max_api_tokens)
            if test_code:
                from pse.feedback.code_exec import CodeExecutionVerifier
                assert isinstance(self.verifier, CodeExecutionVerifier)
                result = self.verifier.verify_with_tests(task, api_output, test_code)
            else:
                result = self.verifier.verify(task, api_output)
            ep = SteeringEpisode(observation=obs, action=action, success=result.success, score=result.score, feedback_text=result.feedback_text, metadata=result.metadata)
            episodes.append(ep); self._record(ep)
            if result.success:
                return {"success": True, "output": api_output, "feedback": result.feedback_text, "attempts": attempt + 1, "episodes": episodes}
            obs = SteeringObservation(task=task, last_prompt=action.rewritten_prompt, last_output=api_output, verifier_feedback=result.feedback_text)
        return {"success": False, "output": api_output, "feedback": result.feedback_text, "attempts": 1 + self.max_retries, "episodes": episodes}

    def _call_api(self, prompt: str, max_tokens: int) -> str:
        try:
            r = requests.post(f"{self.api_base}/responses", headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={"model": self.model, "input": prompt, "stream": False, "max_output_tokens": max_tokens}, timeout=120)
            r.raise_for_status(); data = r.json()
            for item in data.get("output", []):
                if item.get("type") == "message":
                    for c in item.get("content", []):
                        if "text" in c: return c["text"]
            return "[No text output]"
        except Exception as e: return f"[API ERROR: {e}]"

    def _record(self, ep: SteeringEpisode):
        p, r = self.steering.build_training_text(ep.observation, ep.action)
        t = Trajectory(prompt=p, response=r, feedback=ep.feedback_text, judge_score=ep.score, is_success=ep.success)
        self.collector.record(t)
        if ep.success:
            self.replay_buffer.add(Experience(trajectory_id=t.id, prompt=p, chosen_response=r, source="live", judge_score=ep.score))
