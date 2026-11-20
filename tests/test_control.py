import sys
import unittest
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gesture_control.control import Action, ActionExecutor, GestureController
from mock_predictions import mock_logits


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.executor = Mock()
        self.controller = GestureController(self.executor, clock=lambda: self.now)
        self.controller.start()

    def submit(self, label, milliseconds):
        self.now = milliseconds / 1000
        self.assertTrue(self.controller.submit(mock_logits(label), self.now))

    def tick(self, milliseconds, action=Action.STOP):
        self.now = milliseconds / 1000
        self.assertEqual(self.controller.tick(), action)

    def activate_zoom(self):
        self.submit("zoom_in", 0)
        self.tick(0)
        self.submit("zoom_in", 125)
        self.tick(125, Action.ZOOM_IN)

    def test_all_actions_repeat_at_independent_intervals_and_steps(self):
        for action in (Action.ZOOM_IN, Action.ZOOM_OUT, Action.SCROLL_UP, Action.SCROLL_DOWN):
            with self.subTest(action=action):
                self.setUp()
                interval, steps = (150, 1) if action.value.startswith("zoom") else (200, 2)
                self.submit(action.value, 0)
                self.tick(0)
                self.submit(action.value, 125)
                self.tick(125, action)
                self.submit(action.value, 250)
                self.tick(125 + interval - 1)
                self.tick(125 + interval + 1, action)
                # After a late tick, dispatch once and schedule from actual time.
                self.tick(600, action)
                self.tick(600)
                self.assertEqual(self.executor.execute.call_count, 3)
                self.executor.execute.assert_called_with(action, steps)

    def test_single_wrong_sample_survives_and_two_matching_samples_switch(self):
        self.activate_zoom()
        self.submit("scroll_up", 250)
        self.tick(276, Action.ZOOM_IN)
        self.submit("zoom_in", 375)
        self.submit("scroll_up", 500)
        self.tick(501, Action.ZOOM_IN)
        self.submit("scroll_up", 625)
        self.tick(625, Action.SCROLL_UP)
        self.executor.execute.assert_called_with(Action.SCROLL_UP, 2)

    def test_two_non_action_predictions_stop_before_the_next_tick(self):
        for label in (None, "no_gesture", "other"):
            with self.subTest(label=label):
                self.setUp()
                self.activate_zoom()
                self.submit(label, 250)
                self.tick(276, Action.ZOOM_IN)
                self.submit(label, 375)
                self.tick(500)
                self.assertEqual(self.executor.execute.call_count, 2)

    def test_timeout_clears_confirmation_and_late_results_cannot_restart_it(self):
        self.activate_zoom()
        self.tick(609, Action.ZOOM_IN)
        self.tick(625)
        self.assertFalse(self.controller.submit(mock_logits("zoom_in"), 0.125))
        self.assertFalse(self.controller.submit(mock_logits("zoom_in"), 0.124))
        self.submit("zoom_in", 750)
        self.tick(750)
        self.submit("zoom_in", 875)
        self.tick(875, Action.ZOOM_IN)

    def test_uncertain_or_different_prediction_does_not_renew_active_timeout(self):
        for label in (None, "scroll_up", "other"):
            with self.subTest(label=label):
                self.setUp()
                self.activate_zoom()
                self.submit(label, 599)
                self.tick(625)
                self.assertEqual(self.executor.execute.call_count, 1)

    def test_timeout_resets_before_processing_a_new_prediction_even_without_tick(self):
        self.submit("zoom_in", 0)
        self.submit("zoom_in", 500)
        self.tick(500)
        self.submit("zoom_in", 625)
        self.tick(625, Action.ZOOM_IN)

    def test_pause_clears_state_and_rejects_predictions_from_before_resume(self):
        self.activate_zoom()
        self.controller.stop()
        self.tick(250)
        self.assertFalse(self.controller.submit(mock_logits("zoom_in"), self.now))
        self.controller.start()
        self.assertFalse(self.controller.submit(mock_logits("zoom_in"), 0.24))
        self.submit("zoom_in", 250)
        self.tick(250)
        self.submit("zoom_in", 375)
        self.tick(375, Action.ZOOM_IN)

    def test_duplicate_out_of_order_and_expired_samples_do_not_count(self):
        self.submit("zoom_in", 125)
        self.assertFalse(self.controller.submit(mock_logits("zoom_in"), 0.125))
        self.assertFalse(self.controller.submit(mock_logits("zoom_in"), 0.120))
        self.tick(125)
        self.now = 0.700
        self.assertFalse(self.controller.submit(mock_logits("zoom_in"), 0.190))
        with self.assertRaises(ValueError):
            self.controller.submit(mock_logits("zoom_in"), 0.701)
        self.submit("zoom_in", 701)
        self.tick(701)

    def test_execution_failure_pauses_control(self):
        self.submit("zoom_in", 0)
        self.submit("zoom_in", 125)
        self.executor.execute.side_effect = RuntimeError("input failed")
        with self.assertRaisesRegex(RuntimeError, "input failed"):
            self.controller.tick()
        self.assertFalse(self.controller.submit(mock_logits("zoom_in"), 0.125))
        self.tick(300)

    def test_background_schedule_dispatches_without_more_predictions(self):
        dispatched, shutdown = Event(), Event()
        self.executor.execute.side_effect = lambda *_: dispatched.set()
        self.submit("zoom_in", 0)
        self.submit("zoom_in", 125)
        runner = Thread(target=self.controller.run, args=(shutdown,))
        runner.start()
        try:
            self.assertTrue(dispatched.wait(2))
            dispatched.clear()
            self.now = 0.300
            self.assertTrue(dispatched.wait(2))
            self.now = 0.625
        finally:
            shutdown.set()
            runner.join(2)
        self.assertFalse(runner.is_alive())
        self.assertEqual(self.executor.execute.call_count, 2)
        self.assertFalse(self.controller.submit(mock_logits("zoom_in"), self.now))


class ExecutorTests(unittest.TestCase):
    def test_wheel_commands_use_signed_native_steps_and_release_ctrl(self):
        backend = Mock(spec=("scroll", "keyDown", "keyUp"))
        executor = ActionExecutor(backend=backend)
        with patch("gesture_control.control.executor.WHEEL_DELTA", 120):
            executor.execute(Action.SCROLL_UP, 2)
            executor.execute(Action.SCROLL_DOWN, 2)
            executor.execute(Action.ZOOM_IN, 1)
            executor.execute(Action.ZOOM_OUT, 1)
            executor.execute(Action.STOP, 0)
        self.assertEqual(
            [(entry[0], entry.args) for entry in backend.mock_calls],
            [
                ("scroll", (240,)), ("scroll", (-240,)),
                ("keyDown", ("ctrl",)), ("scroll", (120,)), ("keyUp", ("ctrl",)),
                ("keyDown", ("ctrl",)), ("scroll", (-120,)), ("keyUp", ("ctrl",)),
            ],
        )
        self.assertTrue(all(entry.kwargs == {"_pause": False} for entry in backend.mock_calls))

    def test_keyboard_fallback_and_modifier_cleanup_on_failure(self):
        backend = Mock(spec=("press", "keyDown", "keyUp"))
        executor = ActionExecutor("shortcut", backend=backend)
        executor.execute(Action.ZOOM_IN, 1)
        backend.press.assert_called_once_with("+", presses=1, _pause=False)
        backend.keyUp.assert_called_once_with("ctrl", _pause=False)
        backend.keyUp.reset_mock()
        backend.press.side_effect = RuntimeError("fail-safe")
        with self.assertRaisesRegex(RuntimeError, "fail-safe"):
            executor.execute(Action.ZOOM_OUT, 1)
        backend.press.assert_called_with("-", presses=1, _pause=False)
        backend.keyUp.assert_called_once_with("ctrl", _pause=False)

    def test_windows_wheel_never_dispatches_over_an_inactive_window(self):
        backend = Mock(spec=("failSafeCheck", "position", "scroll", "keyDown"))
        backend.position.return_value = (100, 100)
        executor = ActionExecutor(backend=backend)
        executor._wheel_target = Mock(return_value=False)
        executor.execute(Action.ZOOM_IN, 1)
        backend.failSafeCheck.assert_called_once()
        executor._wheel_target.assert_called_once_with(100, 100)
        backend.keyDown.assert_not_called()
        backend.scroll.assert_not_called()

    def test_corner_fail_safe_during_wheel_still_releases_ctrl(self):
        backend = Mock(spec=("scroll", "keyDown", "keyUp"))
        backend.scroll.side_effect = RuntimeError("fail-safe")
        backend.keyUp.__wrapped__ = Mock()
        with self.assertRaisesRegex(RuntimeError, "fail-safe"):
            ActionExecutor(backend=backend).execute(Action.ZOOM_IN, 1)
        backend.keyUp.__wrapped__.assert_called_once_with("ctrl", _pause=False)
        backend.keyUp.assert_not_called()
