from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from gesture_control.data.catalog import JesterCatalog
from gesture_control.data.loaders import JesterDataLoaders
from gesture_control.features import MobileNetFeatureExtractor
from gesture_control.training.config import TrainingConfig
from gesture_control.training.runtime import Reproducibility

from .benchmark import ModelBenchmark
from .metrics import EvaluationMetrics
from .report import EvaluationReport
from .temporal import TemporalEvaluation


@dataclass
class EvaluationConfig:
    checkpoint: str = "artifacts/results/gesture_mlp/best.pth"
    data_root: str = "data/jester_subset"
    output_dir: str = "artifacts/results/evaluation"

    split: str = "validation"
    batch_size: int = 64
    num_workers: int = 0

    benchmark_batch_size: int = 8
    warmup: int = 20
    repeats: int = 100

    shuffle_frames: bool = False
    temporal_ablation: bool = False
    extended_benchmark: bool = False

    def __post_init__(self):
        if self.split not in ("validation", "test"):
            raise ValueError("Use validation or test")
        for name in ("shuffle_frames", "temporal_ablation", "extended_benchmark"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")

        minimums = {"benchmark_batch_size": 1, "warmup": 1, "repeats": 2}
        for name, minimum in minimums.items():
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {name}")

    @classmethod
    def load(cls, path, project):
        with Path(path).open(encoding="utf-8") as stream:
            config = cls(**yaml.safe_load(stream))

        root = Path(project)
        for name in ("checkpoint", "data_root", "output_dir"):
            path = root / getattr(config, name)
            setattr(config, name, str(path.resolve()))
        return config


class Evaluator:
    def __init__(self, config, *, device=None):
        self.config = config
        state = torch.load(config.checkpoint, map_location="cpu", weights_only=True)

        # Select by validation macro-F1 选验证集 macro-F1 最高的权重
        best = max(state["history"], key=lambda row: row["macro_f1"])
        if state["epoch"] != best["epoch"] or state["best_f1"] != best["macro_f1"]:
            raise ValueError("Use the checkpoint selected by best validation Macro-F1")

        training = TrainingConfig.from_dict(state["config"])
        if device is not None:
            training.device = device
        Reproducibility.setup(training.seed)
        self.device, self.amp_enabled, self.amp_dtype = Reproducibility.device_settings(training)

        self.model = training.build_model().to(self.device).eval()
        self.extractor = MobileNetFeatureExtractor(
            training.frame_batch_size, pretrained=False
        ).to(self.device)
        self.model.load_state_dict(state["model"])
        self.extractor.load_state_dict(state["extractor"])

        self.training_config = training
        self.epoch, self.best_f1 = state["epoch"], state["best_f1"]
        self.environment = Reproducibility.environment(
            self.device,
            self.amp_dtype if self.amp_enabled else torch.float32,
        )

    def autocast(self):
        return torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled)

    def classify(self, features):
        with self.autocast():
            return self.model(features)

    def forward(self, video):
        with self.autocast():
            return self.model(self.extractor(video))

    @staticmethod
    def records(logits, targets, samples, orders=None):
        if logits.shape != (len(targets), 6):
            raise ValueError("Classifier must return raw logits shaped (B, 6)")
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite logits")

        predictions = logits.argmax(1).cpu().tolist()
        # Keep raw scores for analysis 保留原始分数供分析
        values = logits.float().cpu().tolist()
        rows = []
        for i, (sample, target) in enumerate(zip(samples, targets.tolist())):
            if int(sample["class_id"]) != target:
                raise ValueError("Loader labels do not match subset sample order")
            row = {
                "video_id": sample["video_id"],
                "true_label": target,
                "predicted_label": predictions[i],
            }
            row.update({f"logit_{j}": value for j, value in enumerate(values[i])})
            if orders is not None:
                row["frame_order"] = " ".join(map(str, orders[i].tolist()))
            rows.append(row)
        return rows

    @torch.inference_mode()
    def collect(self, loader, temporal=None):
        rows = []
        if temporal is None and self.config.shuffle_frames:
            temporal = TemporalEvaluation(self.training_config.seed, exhaustive=False)
        for video, targets in tqdm(loader, desc="Evaluation", unit="batch", ascii=True):
            # Match the batch to the sample list 按已处理的数量从清单取出本批样本
            start = len(rows)
            samples = loader.dataset.samples[start : start + len(targets)]

            with self.autocast():
                features = self.extractor(video.to(self.device))
            rows.extend(self.records(self.classify(features), targets, samples))

            if temporal is not None:
                temporal.collect(self, features, targets, samples)

        if len(rows) != len(loader.dataset):
            raise ValueError("Evaluation did not cover the complete split")
        return rows, temporal.shuffled[0] if self.config.shuffle_frames else []

    def run(self):
        config = self.config
        training = self.training_config

        # Check class IDs 核对数据的类别编号与模型一致
        JesterCatalog.check_subset_classes(config.data_root)

        identity = EvaluationReport.data_identity(config.data_root, config.split)
        loaders = JesterDataLoaders(config.data_root, config.batch_size, config.num_workers)
        loader = loaders.loader(config.split)
        if config.benchmark_batch_size > len(loader.dataset):
            raise ValueError("Benchmark batch size exceeds the split size")

        temporal = None
        if config.temporal_ablation:
            temporal = TemporalEvaluation(training.seed, exhaustive=True)
        rows, shuffled = self.collect(loader, temporal)
        model = training.model["target"].replace(":", ".")
        training_run = Path(config.checkpoint).parent.name
        if (
            model == "gesture_control.models.gesture_former.GestureFormerClassifier"
            and training_run.startswith("gesture_former_")
        ):
            model = training_run
        report = EvaluationReport(config.output_dir, model, config.split)

        # Evaluate original order first 先评测原始帧顺序，再评测乱序
        for prefix, records in (("", rows), ("shuffled_", shuffled)):
            if not records:
                continue
            targets = [row["true_label"] for row in records]
            predictions = [row["predicted_label"] for row in records]
            logits = [[row[f"logit_{index}"] for index in range(6)] for row in records]
            metrics = EvaluationMetrics.compute(targets, predictions, logits)
            if prefix:
                # Subtract the original-order score 乱序得分减去原始顺序得分
                metrics["change_from_ordered"] = {
                    key: metrics[key] - baseline[key] for key in ("accuracy", "macro_f1")
                }
            else:
                baseline = metrics
                if temporal is not None:
                    metrics["temporal_ablation"] = temporal.write(report, metrics)
                report.threshold_sweep(EvaluationMetrics.threshold_sweep(targets, predictions, logits))
            report.metrics(metrics, prefix)
            report.predictions(records, prefix + "predictions.csv")

        # Fixed batch for timing 使用固定输入批次测速
        benchmark_loader = JesterDataLoaders(
            config.data_root, config.benchmark_batch_size, config.num_workers
        )
        video, _ = next(iter(benchmark_loader.loader(config.split)))
        profiler = ModelBenchmark(self, config.warmup, config.repeats)
        benchmark = profiler.run(video)
        if config.extended_benchmark:
            from .complexity import ComplexityBenchmark

            benchmark["complexity"] = ComplexityBenchmark.run(config)
            benchmark["gpu_precision_comparison"] = profiler.compare_cuda_precision(video)
        report.log.write_json("benchmark.json", benchmark)

        # Hash sources for comparison 对比评测时用哈希核对源码版本
        package = Path(__file__).resolve().parents[1]
        source_files = (
            "data/catalog.py",
            "data/transforms.py",
            "data/dataset.py",
            "features/mobilenet.py",
            "evaluation/evaluator.py",
            "evaluation/metrics.py",
            "evaluation/benchmark.py",
            "evaluation/complexity.py",
            "evaluation/temporal.py",
        )
        sources = {name: report.digest(package / name) for name in source_files}
        metadata = {
            "model": training.model,
            "checkpoint": config.checkpoint,
            "checkpoint_sha256": report.digest(config.checkpoint),
            "epoch": self.epoch,
            "validation_macro_f1": self.best_f1,
            "evaluation_config": asdict(config),
            "training_config": training.to_dict(),
            "training_log": report.curves(Path(config.checkpoint).parent / "history.csv"),
            "comparison_conditions": {
                "split": config.split,
                "data_manifest_sha256": identity,
                "sources": sources,
                "environment": self.environment,
                "batch_size": config.batch_size,
                "frame_batch_size": training.frame_batch_size,
                "benchmark_batch_size": config.benchmark_batch_size,
                "warmup": config.warmup,
                "repeats": config.repeats,
                "seed": training.seed,
                "shuffle_frames": config.shuffle_frames,
                "temporal_ablation": config.temporal_ablation,
                "extended_benchmark": config.extended_benchmark,
            },
        }
        report.log.write_json("metadata.json", metadata)
        return report.directory
