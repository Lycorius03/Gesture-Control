import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.evaluation import EvaluationConfig, Evaluator
from gesture_control.evaluation.metrics import EvaluationMetrics
from gesture_control.evaluation.report import EvaluationReport
from gesture_control.training.config import TrainingConfig


class FeatureSamples(Dataset):
    def __init__(self):
        self.samples = [{"video_id": str(i + 100), "class_id": str(i)} for i in range(6)]
        self.features = torch.randn(6, 16, 576, generator=torch.Generator().manual_seed(7))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.features[index], index


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "labels").mkdir()
        with (self.root / "labels/classes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["class_id", "class_name"])
            writer.writerows(enumerate(EvaluationMetrics.CLASSES))
        for name in ("labels/validation.csv", "sampling.csv", "verification.json"):
            (self.root / name).write_text("fixture", encoding="utf-8")

        self.model = nn.Sequential(nn.Flatten(1), nn.Linear(16 * 576, 6))
        training = TrainingConfig(
            model={"target": "fixture:Classifier", "kwargs": {}}, device="cpu"
        )
        self.state = {
            "epoch": 1,
            "best_f1": 0.5,
            "history": [{"epoch": 1, "macro_f1": 0.5}],
            "config": training.to_dict(),
            "model": self.model.state_dict(),
            "extractor": {},
        }
        self.checkpoint = self.root / "best.pth"
        torch.save(self.state, self.checkpoint)

        self.config = EvaluationConfig(
            checkpoint=str(self.checkpoint),
            data_root=str(self.root),
            output_dir=str(self.root / "results"),
            batch_size=4,
            benchmark_batch_size=2,
            warmup=1,
            repeats=2,
            shuffle_frames=True,
        )

    def evaluator(self):
        with (
            patch.object(TrainingConfig, "build_model", return_value=copy.deepcopy(self.model)),
            patch(
                "gesture_control.evaluation.evaluator.MobileNetFeatureExtractor",
                return_value=nn.Identity(),
            ),
        ):
            return Evaluator(self.config)

    def run_evaluation(self):
        evaluator = self.evaluator()
        dataset = FeatureSamples()
        with patch("gesture_control.evaluation.evaluator.JesterDataLoaders") as loaders:
            loaders.side_effect = lambda root, batch, workers: type(
                "Loaders",
                (),
                {
                    "loader": lambda instance, split: DataLoader(
                        dataset, batch_size=batch
                    )
                },
            )()
            directory = evaluator.run()
        return evaluator, directory

    def test_metrics_and_undefined_negative_rate(self):
        result = EvaluationMetrics.compute([0, 1, 2, 3, 4, 4, 5, 5], [0, 1, 2, 3, 0, 5, 4, 3])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["negative_ftr"], 0.5)
        self.assertEqual(result["false_triggers"], 2)
        self.assertEqual(result["negative_samples"], 4)
        self.assertEqual(len(result["per_class"]), 6)
        result = EvaluationMetrics.compute([0], [0])
        self.assertAlmostEqual(result["macro_f1"], 1 / 6)
        self.assertIsNone(result["negative_ftr"])
        for targets, predictions in (([], []), ([0], [6]), ([0, 1], [0])):
            with self.assertRaises(ValueError):
                EvaluationMetrics.compute(targets, predictions)

    def test_full_run_preserves_weights_and_ids(self):
        self.config.temporal_ablation = True
        evaluator, directory = self.run_evaluation()
        with (directory / "predictions.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["video_id"] for row in rows], [str(i + 100) for i in range(6)])
        self.assertEqual([int(row["true_label"]) for row in rows], list(range(6)))
        self.assertEqual(len([key for key in rows[0] if key.startswith("logit_")]), 6)
        self.assertTrue((directory / "confusion_matrix.png").is_file())
        self.assertTrue((directory / "normalized_confusion_matrix.png").is_file())
        self.assertTrue((directory / "threshold_sensitivity.png").is_file())
        self.assertTrue((directory / "shuffled_predictions.csv").is_file())
        with (directory / "temporal_trials.csv").open(newline="", encoding="utf-8") as stream:
            trials = list(csv.DictReader(stream))
        self.assertEqual([row["condition"] for row in trials], ["ordered"] + ["shuffle"] * 10 + ["reverse"])
        temporal = json.loads((directory / "metrics.json").read_text())["temporal_ablation"]
        accuracy = torch.tensor([float(row["accuracy"]) for row in trials[1:-1]])
        self.assertAlmostEqual(temporal["shuffle"]["accuracy"]["mean"], accuracy.mean().item())
        self.assertAlmostEqual(temporal["shuffle"]["accuracy"]["std"], accuracy.std().item())
        self.assertFalse(evaluator.model.training)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, evaluator.model.state_dict()[key], rtol=0, atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in evaluator.model.parameters()))
        benchmark = json.loads((directory / "benchmark.json").read_text())
        self.assertEqual(benchmark["full_model"]["latency"]["batch_size"], 1)
        self.assertEqual(benchmark["full_model"]["throughput"]["batch_size"], 2)
        self.assertGreater(benchmark["full_model"]["throughput"]["videos_per_second"], 0)
        self.assertIsNone(benchmark["full_model"]["latency"]["peak_allocated_bytes"])

    def test_score_metrics_and_action_rates(self):
        targets = list(range(6))
        logits = 3 * torch.eye(6, dtype=torch.float64)
        scores = EvaluationMetrics.compute(targets, targets, logits.numpy())
        cross_entropy = nn.functional.cross_entropy(logits, torch.arange(6)).item()
        self.assertAlmostEqual(scores["loss"], cross_entropy)
        self.assertEqual(scores["macro_roc_auc_ovr"], 1.0)
        self.assertAlmostEqual(scores["ece"], 1 - logits.softmax(1)[0, 0].item())
        self.assertEqual(scores["normalized_confusion_matrix"], torch.eye(6).tolist())

        predictions = [1, 4, 0, 3, 0, 5]
        logits = logits[predictions].numpy()
        scores = EvaluationMetrics.compute(targets, predictions, logits)
        self.assertEqual(scores["miss_rate"], 0.25)
        self.assertEqual(scores["wrong_action_rate"], 0.5)
        self.assertEqual(scores["reverse_action_rate"], 0.25)
        sweep = EvaluationMetrics.threshold_sweep(targets, predictions, logits)
        for key in ("miss_rate", "wrong_action_rate", "negative_ftr"):
            self.assertEqual(sweep[0][key], scores[key])
        self.assertEqual(sweep[-1]["miss_rate"], 1.0)
        self.assertEqual(sweep[-1]["negative_ftr"], 0.0)
        self.assertIsNone(EvaluationMetrics.compute([0], [1], logits[:1])["macro_roc_auc_ovr"])

    def test_permutations_are_independent_of_batch_size(self):
        evaluator = self.evaluator()
        dataset = FeatureSamples()
        ordered, shuffled = evaluator.collect(DataLoader(dataset, batch_size=4))
        # Repeat with a smaller batch 用较小批量评测相同视频
        other_ordered, other_shuffled = evaluator.collect(DataLoader(dataset, batch_size=1))
        self.assertEqual(
            [r["frame_order"] for r in shuffled],
            [r["frame_order"] for r in other_shuffled],
        )
        self.assertEqual([r["video_id"] for r in ordered], [r["video_id"] for r in other_ordered])
        for row in shuffled:
            self.assertEqual(sorted(map(int, row["frame_order"].split())), list(range(16)))
        self.config.shuffle_frames = False
        self.assertEqual(evaluator.collect(DataLoader(dataset, batch_size=4))[1], [])

    def test_comparison_and_overwrite_protection(self):
        _, first = self.run_evaluation()
        _, second = self.run_evaluation()
        self.assertNotEqual(first, second)
        destination = self.root / "comparison"
        EvaluationReport.compare([first, second], destination)
        self.assertTrue((destination / "comparison.md").is_file())
        with self.assertRaises(FileExistsError):
            EvaluationReport.compare([first, second], destination)
        metadata = json.loads((second / "metadata.json").read_text())
        metadata["comparison_conditions"]["split"] = "test"
        (second / "metadata.json").write_text(json.dumps(metadata))
        with self.assertRaises(ValueError):
            EvaluationReport.compare([first, second], self.root / "invalid")

    def test_reject_nonbest_checkpoint_and_invalid_logits(self):
        self.state["epoch"] = 2
        torch.save(self.state, self.checkpoint)
        with self.assertRaises(ValueError):
            self.evaluator()
        for logits, error in (
            (torch.zeros(1, 5), ValueError),
            (torch.full((1, 6), float("nan")), FloatingPointError),
        ):
            with self.assertRaises(error):
                Evaluator.records(logits, torch.tensor([0]), [{"video_id": "1", "class_id": "0"}])
        with self.assertRaises(ValueError):
            EvaluationConfig(split="train")

    def test_training_curves_use_existing_log(self):
        report = EvaluationReport(self.root / "reports", "fixture", "validation")
        history = self.root / "history.csv"
        self.assertIsNone(report.curves(history))
        history.write_text(
            "epoch,train_loss,validation_loss,accuracy,macro_f1,learning_rate\n"
            "1,1.5,1.6,0.4,0.3,0.0003\n2,1.2,1.4,0.5,0.4,0.0002\n",
            encoding="utf-8",
        )
        source = report.curves(history)
        self.assertEqual(source["sha256"], report.digest(history))
        self.assertTrue((report.directory / "training_curves.png").is_file())

    def test_class_mapping_and_prediction_order_are_checked(self):
        evaluator = self.evaluator()
        (self.root / "labels/classes.csv").write_text(
            "class_id,class_name\n0,wrong\n", encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            evaluator.run()
        with self.assertRaises(ValueError):
            Evaluator.records(
                torch.zeros(1, 6),
                torch.tensor([0]),
                [{"video_id": "1", "class_id": "1"}],
            )


if __name__ == "__main__":
    unittest.main()
