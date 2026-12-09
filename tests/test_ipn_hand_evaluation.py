import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_recognition.data.ipn_hand import CLASSES, iter_clips, sample_frames
from gesture_recognition.evaluation.ipn_hand import IPNHandMetrics, probabilities


class IndexedCapture:
    def __init__(self):
        self.index = 0
        self.released = False

    def grab(self):
        self.index += 1
        return True

    def retrieve(self):
        return True, np.array([[[90, 40, self.index]]], dtype=np.uint8)

    def release(self):
        self.released = True


class IPNHandEvaluationTests(unittest.TestCase):
    def test_sequential_decode_uses_one_based_inclusive_boundaries(self):
        capture = IndexedCapture()
        segments = [
            {"sample_id": "clip:2-4", "video_path": "clip.avi", "start_frame": 2, "end_frame": 4},
            {"sample_id": "clip:5-20", "video_path": "clip.avi", "start_frame": 5, "end_frame": 20},
        ]
        with patch("gesture_recognition.data.ipn_hand.open_video", return_value=capture) as open_video:
            clips = list(iter_clips(Path("ipn"), segments))
        open_video.assert_called_once_with(Path("ipn/clip.avi"))
        self.assertTrue(capture.released)

        (short, short_rgb), (long, long_rgb) = clips
        self.assertEqual((short, long), tuple(segments))
        self.assertEqual(short_rgb.shape, (16, 1, 1, 3))
        self.assertEqual(short_rgb[:, 0, 0, 0].tolist(), [2] * 8 + [3] * 7 + [4])
        self.assertEqual(long_rgb[:, 0, 0, 0].tolist(), list(range(5, 21)))
        self.assertEqual(short_rgb[0, 0, 0].tolist(), [2, 40, 90])
        np.testing.assert_array_equal(sample_frames(7, 7), [7] * 16)

    def test_hand_direction_and_probability_sum(self):
        raw, mapped = probabilities(torch.tensor([
            [7., 0., 0., 0., 0., 0.],
            [0., 7., 0., 0., 0., 0.],
            [0., 0., 1.5, 0., 1.1, 1.1],
        ]))
        self.assertEqual(raw.argmax(1).tolist(), [0, 1, 2])
        self.assertEqual(
            [CLASSES[index] for index in mapped.argmax(1).tolist()],
            ["swipe_up", "swipe_down", "non_command"],
        )
        torch.testing.assert_close(mapped[:, -1], raw[:, 4] + raw[:, 5])
        torch.testing.assert_close(mapped.sum(1), torch.ones(3))

    def test_nftr_uses_only_true_non_commands(self):
        targets = [*CLASSES, "non_command", "swipe_up"]
        predictions = [*CLASSES, "swipe_up", "non_command"]
        metrics = IPNHandMetrics.compute(
            [CLASSES.index(label) for label in targets],
            [CLASSES.index(label) for label in predictions],
        )
        self.assertEqual(metrics["negative_samples"], 2)
        self.assertEqual(metrics["negative_ftr"], 0.5)
        self.assertEqual(metrics["balanced_accuracy"], 0.8)
        self.assertEqual(metrics["confusion_matrix"][-1], [1, 0, 0, 0, 1])
