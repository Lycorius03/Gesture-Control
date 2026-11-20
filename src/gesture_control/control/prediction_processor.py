from collections import Counter, deque
from dataclasses import dataclass
from enum import StrEnum
from math import exp, fsum, isfinite

from ..data.catalog import JesterCatalog


class Action(StrEnum):
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"
    SCROLL_UP = "scroll_up"
    SCROLL_DOWN = "scroll_down"
    STOP = "stop"


CLASS_NAMES = JesterCatalog.TARGET_CLASSES
CLASS_ACTIONS = tuple(
    Action.STOP if name in {"no_gesture", "other"} else Action(name)
    for name in CLASS_NAMES
)


@dataclass(frozen=True)
class Prediction:
    class_name: str
    confidence: float
    raw_action: Action | None
    candidate: Action | None


class PredictionProcessor:
    def __init__(self, confidence_threshold=0.80, window_size=3):
        if not 0 < confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be in (0, 1]")
        if window_size < 1:
            raise ValueError("Prediction window must contain at least one sample")
        self.confidence_threshold = confidence_threshold
        self.window = deque(maxlen=window_size)
        self.majority = window_size // 2 + 1

    def reset(self):
        self.window.clear()

    def process(self, logits):
        values = tuple(logits)
        if len(values) != len(CLASS_NAMES) or any(getattr(value, "ndim", 0) for value in values):
            raise ValueError("Expected a one-dimensional vector of six logits")
        values = tuple(map(float, values))
        if not all(map(isfinite, values)):
            raise ValueError("Logits must be finite")

        class_id = max(range(len(values)), key=values.__getitem__)
        weights = [exp(value - values[class_id]) for value in values]
        confidence = weights[class_id] / fsum(weights)
        raw_action = CLASS_ACTIONS[class_id] if confidence >= self.confidence_threshold else None

        # Uncertain samples occupy a slot and can displace older votes.
        self.window.append(raw_action)
        votes = Counter(action for action in self.window if action is not None)
        candidate = next((action for action, count in votes.items() if count >= self.majority), None)
        return Prediction(CLASS_NAMES[class_id], confidence, raw_action, candidate)
