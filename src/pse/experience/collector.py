from __future__ import annotations
from collections import deque
import threading
from pse.experience.types import Trajectory

class ExperienceCollector:
    def __init__(self):
        self._pending: deque[Trajectory] = deque(); self._processed_ids: set[str] = set()
        self._total = 0; self._lock = threading.Lock()

    def record(self, t: Trajectory):
        with self._lock: self._pending.append(t); self._total += 1

    def get_pending(self) -> list[Trajectory]:
        with self._lock: return list(self._pending)

    def mark_processed(self, ids: set[str]):
        with self._lock:
            self._processed_ids.update(ids)
            self._pending = deque(t for t in self._pending if t.id not in self._processed_ids)

    def pending_count(self) -> int:
        with self._lock: return len(self._pending)

    def stats(self) -> dict:
        with self._lock:
            return {"total_recorded": self._total, "pending": len(self._pending), "processed": len(self._processed_ids)}
