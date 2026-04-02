from __future__ import annotations

from pse.model.base import ModelManager
from pse.steering.schema import SteeringAction, SteeringObservation

PROGRAM_MARKER = "write a complete python program that reads from stdin and writes to stdout"
FUNCTION_MARKER = "return only the python function code"
_TASK_CLIP_CHARS = 1400
_TEXT_CLIP_CHARS = 700


def _clip_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = max(1, int(limit * 0.65))
    tail = max(1, limit - head - 5)
    return text[:head].rstrip() + "\n...\n" + text[-tail:].lstrip()


def detect_task_mode(task: str) -> str:
    lower = task.lower()
    if PROGRAM_MARKER in lower or ("stdin" in lower and "stdout" in lower):
        return "program"
    if "write a python function" in lower or FUNCTION_MARKER in lower:
        return "function"
    return "generic"


def build_rewrite_prompt(obs: SteeringObservation) -> str:
    mode = detect_task_mode(obs.task)
    lines = [
        "Rewrite this coding prompt to help the AI produce correct Python code.",
    ]
    if mode == "program":
        lines.append(
            "Keep it as a complete Python program task that reads from stdin and writes to stdout. "
            "Do not convert it into a function, class, method, explanation, or markdown response."
        )
    elif mode == "function":
        lines.append(
            "Keep it as a Python function task. Do not convert it into a complete stdin/stdout program, "
            "class, method, explanation, or markdown response."
        )
    else:
        lines.append("Preserve the original task format and requested output style.")
    lines.append("Return only the rewritten coding prompt.")
    lines.append(f"Task: {_clip_middle(obs.task, _TASK_CLIP_CHARS)}")

    if obs.last_prompt:
        lines.append(
            f"Previous rewritten prompt: {_clip_middle(obs.last_prompt, _TEXT_CLIP_CHARS)}"
        )
    if obs.last_output:
        lines.append(
            f"Previous model output: {_clip_middle(obs.last_output, _TEXT_CLIP_CHARS)}"
        )
    if obs.verifier_feedback:
        lines.append(
            f"Previous error: {_clip_middle(obs.verifier_feedback, _TEXT_CLIP_CHARS)}"
        )

    if obs.last_prompt or obs.last_output or obs.verifier_feedback:
        lines.append(
            "Fix the failure while preserving the original task type and any required I/O format."
        )
    else:
        lines.append(
            "Make the requirements precise and unambiguous without changing the task type."
        )
    return "\n".join(lines)


def _sanitize_rewrite(raw: str, obs: SteeringObservation) -> str:
    text = raw.strip()
    if not text:
        return obs.task

    lower = text.lower()
    for marker in ("## improved prompt", "improved prompt:", "rewritten prompt:"):
        idx = lower.find(marker)
        if idx >= 0:
            text = text[idx + len(marker):].strip()
            lower = text.lower()

    if text.lower().startswith("do not write any other text."):
        text = text.split("\n", 1)[1].strip() if "\n" in text else ""
        lower = text.lower()

    bad_meta = (
        "## current prompt",
        "## current attempt",
        "## improved prompt",
        "## my attempt",
        "## your task",
    )
    if any(marker in lower for marker in bad_meta):
        return obs.task

    mode = detect_task_mode(obs.task)
    if mode == "program":
        if (
            "write a python function" in lower
            or "return only the python function code" in lower
            or "class solution" in lower
        ):
            return obs.task
        if "stdin" not in lower or "stdout" not in lower:
            return obs.task
    elif mode == "function":
        if "complete python program" in lower and "stdin" in lower and "stdout" in lower:
            return obs.task

    return text or obs.task


class SteeringModule:
    def __init__(self, model_manager: ModelManager, max_new_tokens: int = 512):
        self._mm = model_manager
        self._max = max_new_tokens

    def rewrite(self, obs: SteeringObservation) -> SteeringAction:
        raw = self._mm.generate(build_rewrite_prompt(obs), max_new_tokens=self._max).strip()
        return SteeringAction(rewritten_prompt=_sanitize_rewrite(raw, obs))

    def rewrite_batch(self, observations: list[SteeringObservation]) -> list[SteeringAction]:
        prompts = [build_rewrite_prompt(obs) for obs in observations]
        outputs = self._mm.generate_batch(prompts, max_new_tokens=self._max)
        return [
            SteeringAction(rewritten_prompt=_sanitize_rewrite(output.strip(), obs))
            for obs, output in zip(observations, outputs, strict=False)
        ]

    def build_training_text(self, obs: SteeringObservation, act: SteeringAction) -> tuple[str, str]:
        return build_rewrite_prompt(obs), act.rewritten_prompt
