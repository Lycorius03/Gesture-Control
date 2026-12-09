import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_recognition.evaluation.matrix import classification_rows
from gesture_recognition.evaluation.metrics import EvaluationMetrics
from gesture_recognition.evaluation.temporal import TRIALS, frame_orders


class EvaluationTests(unittest.TestCase):
    def test_metric_definitions_and_thresholds(self):
        targets = np.arange(6)
        predicted = np.array([1, 4, 0, 3, 0, 5])
        logits = 3 * np.eye(6)[predicted]
        log_probs = EvaluationMetrics.log_probabilities(logits)
        probs = np.exp(log_probs)
        scores = EvaluationMetrics.compute(targets, predicted, log_probs, probs)
        cross_entropy = torch.nn.functional.cross_entropy(torch.tensor(logits), torch.arange(6))
        self.assertAlmostEqual(scores["loss"], cross_entropy.item())
        self.assertAlmostEqual(scores["ece"], abs(2 / 6 - probs[0, 1]))
        self.assertEqual(scores["miss_rate"], 0.25)
        self.assertEqual(scores["wrong_action_rate"], 0.5)
        self.assertEqual(scores["reverse_action_rate"], 0.25)
        self.assertEqual(scores["negative_ftr"], 0.5)
        self.assertEqual(scores["per_class"]["scroll_down"]["false_triggers"], 1)
        self.assertEqual(scores["per_class"]["scroll_down"]["reversed_action"], 1)
        self.assertEqual(scores["per_class"]["scroll_up"]["missed_as_negative"], 1)
        self.assertEqual(scores["micro_f1"], scores["accuracy"])
        self.assertAlmostEqual(scores["weighted_f1"], scores["macro_f1"])

        sweep = EvaluationMetrics.threshold_sweep(targets, predicted, probs)
        self.assertEqual(len(sweep), 21)
        for key in ("miss_rate", "wrong_action_rate", "negative_ftr"):
            self.assertEqual(sweep[0][key], scores[key])
        self.assertEqual(sweep[-1]["miss_rate"], 1)
        self.assertEqual(sweep[-1]["negative_ftr"], 0)
        self.assertEqual(sweep[-1]["confidence_rejection_rate"], 1)
        self.assertIsNone(sweep[-1]["selective_accuracy"])

    def test_absent_classes_and_macro_ovr_auc(self):
        log_probs = EvaluationMetrics.log_probabilities(3 * np.eye(6))
        perfect = EvaluationMetrics.compute(range(6), range(6), log_probs, np.exp(log_probs))
        self.assertEqual(perfect["macro_roc_auc_ovr"], 1)
        self.assertEqual(perfect["normalized_confusion_matrix"], np.eye(6).tolist())

        incomplete = EvaluationMetrics.compute([0], [0], log_probs[:1], np.exp(log_probs[:1]))
        self.assertEqual(incomplete["macro_f1"], 1 / 6)
        self.assertEqual(incomplete["balanced_accuracy"], 1)
        self.assertIsNone(incomplete["negative_ftr"])
        self.assertIsNone(incomplete["macro_roc_auc_ovr"])

    def test_temporal_orders_and_summary(self):
        samples = [
            {"video_id": str(i + 10), "class_id": str(i), "original_label": "fixture"}
            for i in range(6)
        ]
        all_orders = frame_orders(samples, 16, 42, "cpu")
        separate = frame_orders(samples[3:4], 16, 42, "cpu")
        self.assertEqual(len(all_orders), TRIALS + 1)
        for full, one in zip(all_orders, separate):
            torch.testing.assert_close(full[3], one[0])
        self.assertEqual(all_orders[-1][3].tolist(), list(reversed(range(16))))

        targets = np.arange(6)
        temporal = [targets] * (TRIALS - 1) + [np.roll(targets, 1)] * 2
        tables = classification_rows(torch.eye(6), samples, EvaluationMetrics, temporal, 42)
        trials = tables["temporal_ablation"]
        self.assertEqual([row["condition"] for row in trials],
                         ["ordered"] + ["shuffle"] * TRIALS + ["reverse", "shuffle_mean"])
        self.assertEqual(trials[-2]["accuracy_delta"], -1)
        self.assertEqual(trials[-2]["accuracy_relative_drop"], 1)
        self.assertEqual(trials[-1]["accuracy"], 0.9)
        self.assertAlmostEqual(trials[-1]["accuracy_std"], np.std([1] * 9 + [0], ddof=1))

if __name__ == "__main__":
    unittest.main()
