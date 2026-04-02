from __future__ import annotations
import json, random, threading
from pathlib import Path
from pse.experience.types import Experience

class ReplayBuffer:
    def __init__(self, max_size: int = 1000, priority_alpha: float = 0.6):
        self._buf: list[Experience] = []; self._max = max_size; self._lock = threading.Lock()
        self._alpha = priority_alpha

    def add(self, e: Experience):
        with self._lock:
            self._buf.append(e)
            if len(self._buf) > self._max: self._buf.pop(0)

    def sample(self, n: int) -> list[Experience]:
        with self._lock:
            if not self._buf: return []
            k = min(n, len(self._buf))
            weights = [max(float(e.judge_score or 0.0), 1e-6) ** self._alpha for e in self._buf]
            return random.choices(self._buf, weights=weights, k=k)

    def size(self) -> int:
        with self._lock: return len(self._buf)

    def save(self, path: str | Path):
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(p, "w") as f:
                for e in self._buf:
                    f.write(json.dumps({
                        "id": e.id,
                        "trajectory_id": e.trajectory_id,
                        "prompt": e.prompt,
                        "response": e.chosen_response,
                        "score": e.judge_score,
                        "source": e.source,
                    }) + "\n")

    def load(self, path: str | Path):
        p = Path(path)
        if not p.exists(): return
        with self._lock:
            with open(p) as f:
                for line in f:
                    d = json.loads(line)
                    self._buf.append(Experience(
                        trajectory_id=d.get("trajectory_id", d.get("id", "")),
                        prompt=d["prompt"],
                        chosen_response=d["response"],
                        judge_score=d.get("score", 0.0),
                        source=d.get("source", "live"),
                    ))
