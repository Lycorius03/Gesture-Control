import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.models.gesture_former import GestureFormerClassifier
from gesture_control.models.gesture_mlp import MLPClassifier
from gesture_control.training import Trainer, TrainingConfig
from gesture_control.training.metrics import ClassificationMetrics
from gesture_control.training.runtime import Reproducibility


class RandomFeatures(Dataset):
    def __len__(self):
        return 7

    def __getitem__(self, index):
        noise = torch.rand(16, 576) + random.random() + np.random.random()
        return noise + index / 10, index % 6


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def trainer(self, name, **kwargs):
        config = TrainingConfig(
            output_dir=str(self.root / name), device="cpu", epochs=4, **kwargs
        )
        Reproducibility.setup(config.seed)
        model = nn.Sequential(
            nn.Flatten(1),
            nn.Dropout(0.2),
            nn.Linear(16 * 576, 6),
        )
        return Trainer(config, model, nn.Identity())

    @staticmethod
    def loaders():
        return [DataLoader(RandomFeatures(), batch_size=3, shuffle=shuffle) for shuffle in (True, False)]

    def test_metrics_weighting_and_missing_classes(self):
        metrics = ClassificationMetrics()
        metrics.update(torch.eye(6)[[0, 1]], torch.tensor([0, 1]), torch.tensor(2.0))
        metrics.update(torch.eye(6)[[0]], torch.tensor([1]), torch.tensor(5.0))
        result = metrics.compute()
        self.assertEqual(result["loss"], 3.0)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 9)
        with self.assertRaises(ValueError):
            ClassificationMetrics().compute()

    def test_resume_matches_uninterrupted_training(self):
        full = self.trainer("full")
        full.fit(*self.loaders())
        interrupted = self.trainer("resumed")
        original_save = interrupted.checkpoint.save

        # Interrupt after saving 保存检查点后模拟中断
        def stop_after_save(trainer, epoch, improved):
            original_save(trainer, epoch, improved)
            if epoch == 2:
                raise InterruptedError("Simulated interruption")

        with patch.object(interrupted.checkpoint, "save", side_effect=stop_after_save):
            with self.assertRaises(InterruptedError):
                interrupted.fit(*self.loaders())
        resumed = self.trainer("resumed")
        resumed.fit(*self.loaders(), resume=True)

        self.assertEqual(full.history, resumed.history)
        self.assertEqual(full.scheduler.state_dict(), resumed.scheduler.state_dict())
        for key, value in full.model.state_dict().items():
            self.assertTrue(torch.equal(value, resumed.model.state_dict()[key]))
        saved = torch.load(self.root / "resumed/last.pth", weights_only=True)
        self.assertEqual(saved["epoch"], 4)
        self.assertEqual(saved["history"], resumed.history)
        self.assertEqual(len((self.root / "resumed/history.csv").read_text().splitlines()), 5)
        best = torch.load(self.root / "resumed/best.pth", weights_only=True)
        self.assertEqual(
            best["epoch"],
            max(resumed.history, key=lambda row: row["macro_f1"])["epoch"],
        )
        self.assertEqual(best["best_f1"], max(row["macro_f1"] for row in resumed.history))
        with self.assertRaises(FileExistsError):
            self.trainer("resumed").fit(*self.loaders())
        with self.assertRaisesRegex(ValueError, "config differs"):
            self.trainer("resumed", learning_rate=0.1).fit(*self.loaders(), resume=True)

    def test_early_stopping_ties_and_completed_resume(self):
        trainer = self.trainer("stopped", patience=2)
        scores = iter([0.5, 0.5, 0.4])

        def epoch_result(loader, epoch, training=False, **kwargs):
            if training:
                trainer.optimizer.zero_grad()
                sum(p.sum() for p in trainer.model.parameters()).backward()
                trainer.optimizer.step()
            return {
                "loss": 1.0,
                "accuracy": 0.5,
                "macro_f1": 0.0 if training else next(scores),
            }

        with patch.object(trainer, "run_epoch", side_effect=epoch_result):
            trainer.fit(None, None)
        self.assertEqual(len(trainer.history), 3)
        best = torch.load(self.root / "stopped/best.pth", weights_only=True)
        self.assertEqual(best["epoch"], 1)
        resumed = self.trainer("stopped", patience=2)
        with patch.object(resumed, "run_epoch", side_effect=AssertionError("Already stopped")):
            resumed.fit(None, None, resume=True)
        self.assertEqual(resumed.bad_epochs, 2)

    def test_data_randomness_isolated_from_models(self):
        for workers in (0, 1):
            collected = []
            for draws in (1, 50):
                Reproducibility.setup(42)
                loader = DataLoader(
                    RandomFeatures(), batch_size=3, shuffle=True, num_workers=workers
                )
                batches = []
                for features, targets in Reproducibility.batches(loader, 42, 2):
                    batches.append((features, targets))
                    torch.rand(draws)
                    random.random()
                    np.random.rand(draws)
                collected.append(batches)
            for first, second in zip(*collected):
                self.assertTrue(torch.equal(first[0], second[0]))
                self.assertTrue(torch.equal(first[1], second[1]))

    def test_config_and_model_loading(self):
        config = TrainingConfig.load(PROJECT / "configs/train.yaml", PROJECT)
        former = TrainingConfig.load(PROJECT / "configs/train_former.yaml", PROJECT)
        self.assertEqual(config.batch_size, 64)
        self.assertEqual(config.epochs, 80)
        self.assertIsInstance(config.build_model(), MLPClassifier)
        self.assertIsInstance(former.build_model(), GestureFormerClassifier)
        self.assertNotEqual(config.output_dir, former.output_dir)
        settings = (config.to_dict(), former.to_dict())
        for values in settings:
            del values["model"], values["output_dir"]
        self.assertEqual(*settings)
        with self.assertRaisesRegex(ValueError, "model.target"):
            TrainingConfig().build_model()
        config.model = {
            "target": "torch.nn:Linear",
            "kwargs": {"in_features": 576, "out_features": 6},
        }
        self.assertIsInstance(config.build_model(), nn.Linear)
        for kwargs in ({"epochs": 0}, {"amp": "true"}, {"learning_rate": float("nan")}):
            with self.assertRaises(ValueError):
                TrainingConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
