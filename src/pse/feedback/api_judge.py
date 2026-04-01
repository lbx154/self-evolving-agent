from __future__ import annotations
import json, re, requests
from pse.feedback.base import Verifier, VerifierResult

PROMPT = "You are evaluating Python code.\n\n## Task\n{task}\n\n## Code\n```python\n{code}\n```\n\nRate 0.0-1.0. Output ONLY JSON: {{\"score\": <float>, \"success\": <bool>, \"reasoning\": \"<brief>\"}}"

class APIJudgeVerifier(Verifier):
    def __init__(self, api_base: str = "https://ai4m6.openai.azure.com/openai/v1", api_key: str = "", model: str = "gpt-5.4-6", threshold: float = 0.7):
        self.api_base = api_base.rstrip("/"); self.api_key = api_key; self.model = model; self.threshold = threshold

    def verify(self, task: str, output: str) -> VerifierResult:
        p = PROMPT.format(task=task, code=output)
        try:
            r = requests.post(f"{self.api_base}/responses", headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={"model": self.model, "input": p, "stream": False, "max_output_tokens": 256}, timeout=60)
            r.raise_for_status()
            text = ""
            for item in r.json().get("output", []):
                if item.get("type") == "message":
                    for c in item.get("content", []):
                        if "text" in c: text = c["text"]; break
                    if text: break
            if not text: return VerifierResult(False, 0.0, "No text")
            return self._parse(text)
        except Exception as e: return VerifierResult(False, 0.0, f"Error: {e}")

    def _parse(self, text: str) -> VerifierResult:
        try:
            d = json.loads(text.strip()); s = float(d["score"])
            return VerifierResult(s >= self.threshold, s, d.get("reasoning", ""))
        except: pass
        m = re.search(r'"score"\s*:\s*([\d.]+)', text)
        if m: s = float(m.group(1)); return VerifierResult(s >= self.threshold, s, text[:200])
        return VerifierResult(False, 0.0, f"Parse failed: {text[:100]}")
