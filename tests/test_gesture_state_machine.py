import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gesture_control.control import Action, GestureStateMachine, Prediction, State


class GestureStateMachineTests(unittest.TestCase):
    def setUp(self):
        self.machine = GestureStateMachine()

    def observe(self, raw, candidate, state, action):
        result = self.machine.update(Prediction("unused", 1.0, raw, candidate))
        self.assertEqual(self.machine.state, state)
        self.assertEqual(result, action)

    def activate_zoom(self):
        self.observe(Action.ZOOM_IN, None, State.CONFIRMING, Action.STOP)
        self.observe(Action.ZOOM_IN, Action.ZOOM_IN, State.ACTIVE, Action.ZOOM_IN)

    def test_one_mismatch_enters_release_and_can_recover(self):
        self.activate_zoom()
        self.observe(Action.SCROLL_UP, Action.ZOOM_IN, State.RELEASING, Action.ZOOM_IN)
        self.observe(Action.ZOOM_IN, Action.ZOOM_IN, State.ACTIVE, Action.ZOOM_IN)

    def test_switch_requires_consecutive_matches_and_a_majority(self):
        self.activate_zoom()
        self.observe(Action.SCROLL_UP, Action.ZOOM_IN, State.RELEASING, Action.ZOOM_IN)
        self.observe(Action.SCROLL_UP, Action.SCROLL_UP, State.ACTIVE, Action.SCROLL_UP)
        self.observe(Action.ZOOM_OUT, Action.SCROLL_UP, State.RELEASING, Action.SCROLL_UP)
        self.observe(Action.SCROLL_DOWN, None, State.CONFIRMING, Action.STOP)
        self.observe(Action.SCROLL_DOWN, Action.SCROLL_DOWN, State.ACTIVE, Action.SCROLL_DOWN)

    def test_release_uses_latest_samples_even_with_an_old_majority(self):
        self.activate_zoom()
        self.observe(Action.STOP, Action.ZOOM_IN, State.RELEASING, Action.ZOOM_IN)
        self.observe(None, Action.ZOOM_IN, State.IDLE, Action.STOP)

    def test_majority_cannot_confirm_a_nonconsecutive_candidate(self):
        self.observe(Action.ZOOM_IN, None, State.CONFIRMING, Action.STOP)
        self.observe(None, Action.ZOOM_IN, State.IDLE, Action.STOP)
        self.observe(Action.ZOOM_IN, Action.ZOOM_IN, State.CONFIRMING, Action.STOP)
        self.observe(Action.ZOOM_IN, Action.ZOOM_IN, State.ACTIVE, Action.ZOOM_IN)
