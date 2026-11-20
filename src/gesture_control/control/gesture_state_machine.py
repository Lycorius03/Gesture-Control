from enum import StrEnum

from .prediction_processor import Action, Prediction


class State(StrEnum):
    IDLE = "idle"
    CONFIRMING = "confirming"
    ACTIVE = "active"
    RELEASING = "releasing"


class GestureStateMachine:
    def __init__(self, confirm_samples=2, release_samples=2):
        if confirm_samples < 1 or release_samples < 1:
            raise ValueError("Confirmation and release each require at least one sample")
        self.confirm_samples = confirm_samples
        self.release_samples = release_samples
        self.reset()

    def reset(self):
        self.state = State.IDLE
        self.action = Action.STOP
        self._candidate = None
        self._matches = 0
        self._misses = 0

    def update(self, prediction: Prediction) -> Action:
        raw = prediction.raw_action
        if self.action != Action.STOP and raw == self.action:
            self.state = State.ACTIVE
            self._candidate = None
            self._matches = 0
            self._misses = 0
            return self.action

        if raw is None or raw == Action.STOP:
            self._candidate = None
            self._matches = 0
        elif raw == self._candidate:
            self._matches += 1
        else:
            self._candidate = raw
            self._matches = 1

        # Release uses fresh evidence so the voting window adds no extra delay.
        if self.action != Action.STOP:
            self._misses += 1
            if self._misses < self.release_samples:
                self.state = State.RELEASING
                return self.action
            self.action = Action.STOP
            self._misses = 0

        if self._candidate is None:
            self.state = State.IDLE
        elif self._matches >= self.confirm_samples and self._candidate == prediction.candidate:
            self.state = State.ACTIVE
            self.action = self._candidate
        else:
            self.state = State.CONFIRMING
        return self.action
