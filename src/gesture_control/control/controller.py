from math import isfinite
from threading import Event, Lock
from time import monotonic
from typing import Protocol

from .gesture_state_machine import GestureStateMachine
from .prediction_processor import Action, PredictionProcessor


class Executor(Protocol):
    def execute(self, action: Action, steps: int) -> None: ...


class GestureController:
    def __init__(
        self,
        executor: Executor,
        *,
        confidence_threshold=0.80,
        window_size=3,
        confirm_samples=2,
        release_samples=2,
        prediction_ttl=0.50,
        zoom_interval=0.15,
        scroll_interval=0.20,
        zoom_steps=1,
        scroll_steps=2,
        clock=monotonic,
    ):
        if not all(isfinite(value) and value > 0 for value in (prediction_ttl, zoom_interval, scroll_interval)):
            raise ValueError("Prediction TTL and action intervals must be positive and finite")
        if any(not isinstance(steps, int) or steps < 1 for steps in (zoom_steps, scroll_steps)):
            raise ValueError("Action steps must be positive integers")

        self.executor = executor
        self._processor = PredictionProcessor(confidence_threshold, window_size)
        self._machine = GestureStateMachine(confirm_samples, release_samples)
        self._timing = {
            Action.ZOOM_IN: (zoom_interval, zoom_steps),
            Action.ZOOM_OUT: (zoom_interval, zoom_steps),
            Action.SCROLL_UP: (scroll_interval, scroll_steps),
            Action.SCROLL_DOWN: (scroll_interval, scroll_steps),
        }
        self._prediction_ttl = prediction_ttl
        self._clock = clock
        self._lock = Lock()
        self._started_at = None
        self._last_timestamp = None
        self._expires_at = None
        self._next_action_at = None

    def start(self):
        """Enable control. The scheduler runs in run() or through external tick() calls."""
        with self._lock:
            if self._started_at is None:
                self._started_at = self._clock()

    def stop(self):
        """Pause control and clear evidence so resuming requires a fresh gesture."""
        with self._lock:
            self._started_at = None
            self._reset()

    def _reset(self):
        self._processor.reset()
        self._machine.reset()
        self._expires_at = None
        self._next_action_at = None

    def _expire(self, now):
        if self._expires_at is not None and now >= self._expires_at:
            self._reset()

    def submit(self, logits, timestamp: float) -> bool:
        """Accept one logit vector stamped with the clip time on the monotonic clock."""
        if not isfinite(timestamp):
            raise ValueError("Prediction timestamp must be finite")
        with self._lock:
            now = self._clock()
            self._expire(now)
            if self._started_at is None or timestamp < self._started_at:
                return False
            if timestamp > now:
                raise ValueError("Prediction timestamp must use the controller's monotonic clock")
            deadline = timestamp + self._prediction_ttl
            if deadline <= now or (self._last_timestamp is not None and timestamp <= self._last_timestamp):
                return False

            prediction = self._processor.process(logits)
            self._last_timestamp = timestamp
            previous = self._machine.action
            action = self._machine.update(prediction)
            if action != previous:
                self._next_action_at = now if action != Action.STOP else None
            # Only a matching raw prediction can renew an active action's lifetime.
            if action == Action.STOP or prediction.raw_action == action:
                self._expires_at = deadline
            return True

    def tick(self) -> Action:
        """Dispatch at most one action on this scheduler tick."""
        with self._lock:
            now = self._clock()
            self._expire(now)
            if self._next_action_at is None or now < self._next_action_at:
                return Action.STOP

            action = self._machine.action
            interval, steps = self._timing[action]
            try:
                self.executor.execute(action, steps)
            except BaseException:
                self._started_at = None
                self._reset()
                raise
            self._next_action_at = now + interval
            return action

    def run(self, shutdown: Event, *, poll_interval=0.01):
        """Run the scheduler independently of the prediction producer until shutdown."""
        if not isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("Scheduler poll interval must be positive and finite")
        try:
            while not shutdown.is_set():
                self.tick()
                shutdown.wait(poll_interval)
        finally:
            self.stop()
