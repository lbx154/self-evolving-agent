"""DEPRECATED in v1. Kept as stub."""
class SelfJudge:
    def __init__(self, model_manager=None, score_threshold=0.7, max_tokens=256):
        self._threshold = score_threshold
    def filter_quality(self, trajectories):
        return [t for t in trajectories if t.judge_score and t.judge_score >= self._threshold]
