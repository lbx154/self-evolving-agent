from __future__ import annotations
from pse.model.base import ModelManager
from pse.steering.schema import SteeringAction, SteeringObservation

TMPL = "You are a prompt rewriting assistant. Improve the coding prompt so a powerful AI produces correct Python code.\n\n## Task\n{task}\n\n## Previous Attempt\n{prev}\n\nWrite an improved prompt. Output ONLY the improved prompt."

class SteeringModule:
    def __init__(self, model_manager: ModelManager, max_new_tokens: int = 512):
        self._mm = model_manager; self._max = max_new_tokens

    def rewrite(self, obs: SteeringObservation) -> SteeringAction:
        prev = f"Prompt: {obs.last_prompt}\nOutput: {obs.last_output[:500]}\nResult: {obs.verifier_feedback}" if obs.last_output else "(First attempt)"
        return SteeringAction(rewritten_prompt=self._mm.generate(TMPL.format(task=obs.task, prev=prev), max_new_tokens=self._max).strip())

    def build_training_text(self, obs: SteeringObservation, act: SteeringAction) -> tuple[str, str]:
        prev = f"Prompt: {obs.last_prompt}\nOutput: {obs.last_output[:500]}\nResult: {obs.verifier_feedback}" if obs.last_output else "(First attempt)"
        return TMPL.format(task=obs.task, prev=prev), act.rewritten_prompt
