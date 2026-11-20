import csv
import sys
import unittest
from math import exp
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.control import Action, PredictionProcessor
from gesture_control.control.prediction_processor import CLASS_NAMES
from mock_predictions import mock_logits


class PredictionProcessorTests(unittest.TestCase):
    def test_all_logit_columns_match_the_dataset(self):
        mapping = PROJECT / "data/jester_subset/labels/classes.csv"
        if mapping.is_file():
            with mapping.open(newline="", encoding="utf-8") as stream:
                self.assertEqual(
                    [(int(row["class_id"]), row["class_name"]) for row in csv.DictReader(stream)],
                    list(enumerate(CLASS_NAMES)),
                )

        processor = PredictionProcessor()
        for label in CLASS_NAMES:
            with self.subTest(label=label):
                expected = Action.STOP if label in {"no_gesture", "other"} else Action(label)
                prediction = processor.process(mock_logits(label))
                self.assertEqual(prediction.class_name, label)
                self.assertEqual(prediction.raw_action, expected)

    def test_softmax_is_stable_and_threshold_is_inclusive(self):
        logits = [1002.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0]
        confidence = 1 / (1 + 5 * exp(-2))
        accepted = PredictionProcessor(confidence_threshold=confidence).process(logits)
        uncertain = PredictionProcessor().process(logits)
        self.assertAlmostEqual(accepted.confidence, confidence)
        self.assertEqual(accepted.raw_action, Action(CLASS_NAMES[0]))
        self.assertIsNone(uncertain.raw_action)

    def test_majority_filters_jitter_and_uncertain_samples_age_out_old_votes(self):
        processor = PredictionProcessor()
        labels = ("zoom_in", "zoom_in", "scroll_up", "zoom_in", None, None)
        results = [processor.process(mock_logits(label)) for label in labels]
        self.assertEqual(
            [prediction.candidate for prediction in results],
            [None, Action.ZOOM_IN, Action.ZOOM_IN, Action.ZOOM_IN, None, None],
        )
        self.assertIsNone(results[-1].raw_action)
        self.assertAlmostEqual(results[-1].confidence, 1 / 6)

    def test_stop_categories_share_a_vote(self):
        processor = PredictionProcessor()
        processor.process(mock_logits("no_gesture"))
        self.assertEqual(processor.process(mock_logits("other")).candidate, Action.STOP)

    def test_invalid_vectors_do_not_change_the_window(self):
        processor = PredictionProcessor()
        processor.process(mock_logits("zoom_in"))
        for logits in ([0] * 5, [0] * 7, [mock_logits("zoom_in")], [float("nan")] * 6, [float("inf")] * 6):
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                processor.process(logits)
        self.assertEqual(processor.process(mock_logits("zoom_in")).candidate, Action.ZOOM_IN)
