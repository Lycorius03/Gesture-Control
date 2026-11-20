import csv
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.data.catalog import JesterCatalog
from gesture_control.data.loaders import JesterDataLoaders
from gesture_control.evaluation import EvaluationConfig, Evaluator
from gesture_control.evaluation.report import EvaluationReport
from gesture_control.features import MobileNetFeatureExtractor
from gesture_control.models.gesture_former import GestureFormer
from gesture_control.models.gesture_mlp import GestureMLP
from gesture_control.training import Trainer, TrainingConfig
from gesture_control.training.runtime import Reproducibility


class EvaluationIntegrationTests(unittest.TestCase):
    @staticmethod
    def copy_subset(destination):
        source = PROJECT / "data/jester_subset"
        (destination / "labels").mkdir(parents=True)
        shutil.copyfile(source / "labels/classes.csv", destination / "labels/classes.csv")

        # Use three real clips per split, leaving a final batch of one.
        selected = {}
        for split in JesterCatalog.SPLITS:
            name = f"labels/{split}.csv"
            with (source / name).open(newline="", encoding="utf-8") as stream:
                labels = csv.DictReader(stream)
                rows = list(labels)
            clips = [next(row for row in rows if row["class_id"] == i) for i in ("0", "2", "4")]
            selected[split] = [row["video_id"] for row in clips]
            with (destination / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=labels.fieldnames)
                writer.writeheader()
                writer.writerows(clips)
            for video_id in selected[split]:
                shutil.copytree(source / split / video_id, destination / split / video_id)

        with (
            (source / "sampling.csv").open(newline="", encoding="utf-8") as source_stream,
            (destination / "sampling.csv").open("w", newline="", encoding="utf-8") as stream,
        ):
            samples = csv.DictReader(source_stream)
            writer = csv.DictWriter(stream, fieldnames=samples.fieldnames)
            writer.writeheader()
            writer.writerows(row for row in samples if row["video_id"] in selected[row["split"]])
        (destination / "verification.json").write_text(json.dumps(selected), encoding="utf-8")

    def test_real_models_from_training_checkpoint_to_evaluation(self):
        torch.set_num_threads(2)
        models = (
            ("train.yaml", GestureMLP, "classifier"),
            ("train_former.yaml", GestureFormer, "classifierNet"),
        )
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subset = root / "subset"
            self.copy_subset(subset)
            for device in devices:
                runs = []
                for filename, wrapper, head in models:
                    with self.subTest(device=device, model=wrapper.__name__):
                        training = TrainingConfig.load(PROJECT / "configs" / filename, PROJECT)
                        output = root / device / Path(training.output_dir).name
                        training = replace(
                            training,
                            data_root=str(subset),
                            output_dir=str(output),
                            device=device,
                            batch_size=2,
                            frame_batch_size=8,
                            epochs=1,
                        )
                        runs.append(self.train_and_evaluate(training, wrapper, head, root))
                if len(runs) == len(models):
                    comparison = EvaluationReport.compare(runs, root / device / "comparison")
                    self.assertTrue((comparison / "comparison.csv").is_file())

    def train_and_evaluate(self, config, wrapper, head, root):
        Reproducibility.setup(config.seed)
        classifier = config.build_model()
        extractor = MobileNetFeatureExtractor(config.frame_batch_size)
        initial_weights = {name: p.detach().clone() for name, p in classifier.named_parameters()}
        initial_backbone = {name: v.clone() for name, v in extractor.state_dict().items()}
        trainer = Trainer(config, classifier, extractor)
        loaders = JesterDataLoaders(config.data_root, config.batch_size, config.num_workers)
        validation = loaders.loader("validation")
        history = trainer.fit(loaders.loader("train"), validation)

        self.assertEqual(len(history), 1)
        changed = any(
            not torch.equal(initial_weights[name], p.detach().cpu())
            for name, p in classifier.named_parameters()
        )
        self.assertTrue(changed)
        self.assertFalse(extractor.training)
        self.assertTrue(all(p.grad is None for p in extractor.parameters()))
        for name, value in extractor.state_dict().items():
            torch.testing.assert_close(value.cpu(), initial_backbone[name], rtol=0, atol=0)

        output = Path(config.output_dir)
        self.assertTrue((output / "last.pth").is_file())
        settings = EvaluationConfig(
            checkpoint=str(output / "best.pth"),
            data_root=config.data_root,
            output_dir=str(root / "evaluation"),
            batch_size=2,
            benchmark_batch_size=2,
            warmup=1,
            repeats=2,
            shuffle_frames=True,
        )
        evaluation = Evaluator(settings)
        self.assertEqual(evaluation.extractor.frame_batch_size, config.frame_batch_size)
        integrated = wrapper().to(evaluation.device).eval()
        integrated.feature_extractor.frame_batch_size = config.frame_batch_size
        integrated.feature_extractor.load_state_dict(extractor.state_dict())
        getattr(integrated, head).load_state_dict(classifier.state_dict())

        video, _ = next(iter(validation))
        video = video.to(evaluation.device)
        with torch.inference_mode(), evaluation.autocast():
            expected = integrated(video)
            logits = evaluation.forward(video)
        self.assertEqual(logits.shape, (2, 6))
        self.assertTrue(torch.isfinite(logits).all())
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)

        modes = set()

        def record_mode(module, _):
            modes.add((module.training, torch.is_inference_mode_enabled()))

        with evaluation.model.register_forward_pre_hook(record_mode):
            report = evaluation.run()
        self.assertEqual(modes, {(False, True)})
        with (report / "predictions.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(
            [row["video_id"] for row in rows],
            [sample["video_id"] for sample in validation.dataset.samples],
        )
        scores = [[float(row[f"logit_{i}"]) for i in range(6)] for row in rows[:len(video)]]
        torch.testing.assert_close(torch.tensor(scores), expected.float().cpu(), rtol=0, atol=0)

        self.assertTrue((report / "shuffled_predictions.csv").is_file())
        self.assertTrue((report / "training_curves.png").is_file())
        benchmark = json.loads((report / "benchmark.json").read_text(encoding="utf-8"))
        self.assertGreater(benchmark["total_parameters"], benchmark["classifier_parameters"])
        for scope in ("classifier", "full_model"):
            self.assertGreater(benchmark[scope]["latency"]["mean_ms"], 0)
            throughput = benchmark[scope]["throughput"]
            self.assertGreater(throughput["videos_per_second"], 0)
            if config.device == "cuda":
                self.assertGreater(throughput["peak_allocated_bytes"], 0)
            else:
                self.assertIsNone(throughput["peak_allocated_bytes"])
        return report


if __name__ == "__main__":
    unittest.main()
