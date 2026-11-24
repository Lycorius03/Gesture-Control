import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.realtime import (
    CLASS_NAMES,
    Action,
    MotionSegmenter,
    Prediction,
    Segment,
    TriggerPolicy,
    WindowsInput,
    uniform_sample,
)
from gesture_control.realtime.motion import vertical_motion


def prediction(class_name: str, confidence: float) -> Prediction:
    class_id = CLASS_NAMES.index(class_name)
    return Prediction(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        probabilities=tuple(1.0 if index == class_id else 0.0 for index in range(6)),
    )


class RealtimeTests(unittest.TestCase):
    def test_action_mapping(self):
        policy = TriggerPolicy()
        expected = {
            "scroll_down": Action.SCROLL_DOWN,
            "scroll_up": Action.SCROLL_UP,
            "zoom_in": Action.ZOOM_IN,
            "zoom_out": Action.ZOOM_OUT,
            "no_gesture": None,
            "other": None,
        }
        for name, action in expected.items():
            self.assertEqual(policy.action_for(CLASS_NAMES.index(name)), action)

        inverted = TriggerPolicy(invert_scroll=True)
        self.assertEqual(
            inverted.action_for(CLASS_NAMES.index("scroll_down")),
            Action.SCROLL_UP,
        )
        self.assertEqual(
            inverted.action_for(CLASS_NAMES.index("scroll_up")),
            Action.SCROLL_DOWN,
        )

        inverted_zoom = TriggerPolicy(invert_zoom=True)
        self.assertEqual(
            inverted_zoom.action_for(CLASS_NAMES.index("zoom_in")),
            Action.ZOOM_OUT,
        )
        self.assertEqual(
            inverted_zoom.action_for(CLASS_NAMES.index("zoom_out")),
            Action.ZOOM_IN,
        )

    def test_dry_run_wheel_and_ctrl(self):
        windows = WindowsInput(dry_run=True, scroll_steps=2, zoom_steps=1)

        windows.emit(Action.SCROLL_UP)
        self.assertEqual(windows.sent, [("wheel", 120), ("wheel", 120)])

        windows.sent.clear()
        windows.emit(Action.ZOOM_OUT)
        self.assertEqual(
            windows.sent,
            [("key", 0x11, True), ("wheel", -120), ("key", 0x11, False)],
        )
        self.assertFalse(windows._ctrl_down)
        windows.close()

    def test_probe_is_dry_run_safe(self):
        windows = WindowsInput(dry_run=True, scroll_steps=1, zoom_steps=1)
        self.assertEqual(windows.probe(), 3)
        self.assertEqual(
            windows.sent,
            [("wheel", 0), ("key", 0x11, True), ("key", 0x11, False)],
        )
        self.assertFalse(windows._ctrl_down)

    def test_uniform_sampling_spans_the_segment(self):
        frames = [np.full((4, 4, 3), index, dtype=np.uint8) for index in range(30)]
        timestamps = [index / 30.0 for index in range(30)]
        sampled, indices = uniform_sample(frames, timestamps, 16)

        self.assertEqual(len(sampled), 16)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 29)
        self.assertEqual(len(set(indices)), 16)
        self.assertEqual(indices, sorted(indices))
        self.assertEqual(int(sampled[0][0, 0, 0]), 0)
        self.assertEqual(int(sampled[-1][0, 0, 0]), 29)

    def test_short_segment_is_filled_to_sixteen(self):
        # A 10 fps camera can only give about 12 frames for a 1.2 s gesture.
        # Duplicating nearest frames must keep that gesture instead of dropping it.
        frames = [np.full((4, 4, 3), index, dtype=np.uint8) for index in range(12)]
        timestamps = [index / 10.0 for index in range(12)]
        sampled, indices = uniform_sample(frames, timestamps, 16)

        self.assertEqual(len(sampled), 16)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 11)
        self.assertTrue(all(0 <= index < 12 for index in indices))
        self.assertLess(len(set(indices)), 16)
        self.assertEqual(int(sampled[0][0, 0, 0]), 0)
        self.assertEqual(int(sampled[-1][0, 0, 0]), 11)

    def test_active_window_drops_the_return_stroke(self):
        frames = tuple(
            np.full((2, 2, 3), index, dtype=np.uint8) for index in range(30)
        )
        timestamps = tuple(index * 2.0 / 29.0 for index in range(30))
        segment = Segment(frames, timestamps, "test")

        sampled, indices = segment.sample(16, max_seconds=1.10)
        self.assertEqual(len(sampled), 16)
        self.assertEqual(indices[0], 0)
        self.assertLessEqual(timestamps[indices[-1]], 1.10)
        self.assertNotEqual(indices[-1], 29)

    def test_vertical_motion_diagnostic(self):
        def frame_at(y):
            image = np.zeros((90, 160, 3), dtype=np.uint8)
            cv2.rectangle(image, (60, y), (90, y + 30), (255, 255, 255), -1)
            return image

        up = [frame_at(y) for y in range(60, 20, -2)]
        down = list(reversed(up))
        self.assertEqual(vertical_motion(up)[0], "up")
        self.assertEqual(vertical_motion(down)[0], "down")

    def test_segmenter_emits_one_complete_segment(self):
        def frame_at(x):
            image = np.zeros((90, 160, 3), dtype=np.uint8)
            cv2.rectangle(image, (x, 30), (x + 30, 60), (255, 255, 255), -1)
            return image

        sequence = [frame_at(20) for _ in range(12)]
        sequence += [frame_at(x) for x in range(20, 121, 4)]
        sequence += [frame_at(120) for _ in range(18)]

        segmenter = MotionSegmenter(fps=30.0)
        segments = []
        for index, frame in enumerate(sequence):
            segment = segmenter.add(index / 30.0, frame)
            if segment is not None:
                segments.append(segment)

        self.assertEqual(len(segments), 1)
        segment = segments[0]
        self.assertGreaterEqual(segment.duration, 1.0)
        self.assertLessEqual(segment.duration, 2.0)
        self.assertEqual(segment.reason, "silence")
        frames, indices = segment.sample(16)
        self.assertEqual(len(frames), 16)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], len(segment.frames) - 1)

    def test_policy_cooldown_and_opposite_direction(self):
        policy = TriggerPolicy(cooldown=0.60)
        first = policy.decide(prediction("scroll_down", 0.90), 10.0)
        self.assertIsNotNone(first)
        self.assertEqual(first.action, Action.SCROLL_DOWN)
        self.assertIsNone(policy.decide(prediction("scroll_up", 0.90), 10.2))
        opposite = policy.decide(prediction("scroll_up", 0.90), 10.7)
        self.assertIsNotNone(opposite)
        self.assertEqual(opposite.action, Action.SCROLL_UP)

    def test_two_stroke_confirmation(self):
        policy = TriggerPolicy(confirm_strokes=2, confirm_window=2.5, cooldown=0.0)
        self.assertIsNone(policy.decide(prediction("scroll_down", 0.90), 10.0))
        confirmed = policy.decide(prediction("scroll_down", 0.90), 11.0)
        self.assertIsNotNone(confirmed)
        self.assertEqual(confirmed.action, Action.SCROLL_DOWN)

        policy = TriggerPolicy(confirm_strokes=2, confirm_window=2.5, cooldown=0.0)
        self.assertIsNone(policy.decide(prediction("scroll_down", 0.90), 10.0))
        self.assertIsNone(policy.decide(prediction("scroll_up", 0.90), 10.5))
        self.assertIsNotNone(policy.decide(prediction("scroll_up", 0.90), 11.0))

    def test_policy_thresholds(self):
        policy = TriggerPolicy(scroll_threshold=0.50, zoom_threshold=0.55)
        self.assertIsNone(policy.decide(prediction("scroll_down", 0.49), 10.0))
        self.assertIsNotNone(policy.decide(prediction("scroll_down", 0.51), 10.0))
        self.assertIsNone(policy.decide(prediction("zoom_in", 0.54), 11.0))
        self.assertIsNotNone(policy.decide(prediction("zoom_in", 0.56), 11.0))
        self.assertIsNone(policy.decide(prediction("no_gesture", 1.0), 12.0))
        self.assertIsNone(policy.decide(prediction("other", 1.0), 12.0))


if __name__ == "__main__":
    unittest.main()
