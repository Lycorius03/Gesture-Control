import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import matplotlib
import numpy as np

# Plot without a display 绘图无需打开窗口
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from gesture_control.training.experiment import ExperimentLog

from .metrics import EvaluationMetrics


class EvaluationReport:
    def __init__(self, root, model, split):
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        run = timestamp + "_" + uuid4().hex[:8]
        self.directory = Path(root) / model / split / run
        self.directory.mkdir(parents=True, exist_ok=False)
        self.log = ExperimentLog(self.directory)

    @staticmethod
    def digest(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    @classmethod
    def data_identity(cls, root, split):
        root = Path(root)
        # Hash the data manifests 用清单哈希标识数据
        names = [
            f"labels/{split}.csv",
            "labels/classes.csv",
            "sampling.csv",
            "verification.json",
        ]
        return {name: cls.digest(root / name) for name in names}

    def predictions(self, rows, name="predictions.csv"):
        self.log.write_csv(name, rows)

    def metrics(self, metrics, prefix=""):
        self.log.write_json(prefix + "metrics.json", metrics)

        for name, values_format in (
            ("confusion_matrix", "d"), ("normalized_confusion_matrix", ".2f"),
        ):
            display = ConfusionMatrixDisplay(
                np.asarray(metrics[name]), display_labels=EvaluationMetrics.CLASSES
            )
            figure, axis = plt.subplots(figsize=(9, 8))
            display.plot(
                ax=axis,
                cmap="Blues",
                values_format=values_format,
                xticks_rotation=45,
                colorbar=False,
                im_kw={"vmin": 0, "vmax": 1} if name.startswith("normalized") else None,
            )
            figure.tight_layout()
            figure.savefig(self.directory / (prefix + name + ".png"), dpi=160)
            plt.close(figure)

    def threshold_sweep(self, rows):
        self.log.write_csv("threshold_sensitivity.csv", rows)
        figure, axis = plt.subplots(figsize=(8, 4.5))
        thresholds = [row["threshold"] for row in rows]
        for key, label in (
            ("miss_rate", "Miss rate"),
            ("wrong_action_rate", "Wrong action rate"),
            ("negative_ftr", "Negative FTR"),
        ):
            axis.plot(thresholds, [row[key] for row in rows], label=label)
        axis.set(xlabel="Confidence threshold", ylabel="Rate", xlim=(0, 1), ylim=(0, 1))
        axis.legend()
        figure.tight_layout()
        figure.savefig(self.directory / "threshold_sensitivity.png", dpi=160)
        plt.close(figure)

    def curves(self, path):
        path = Path(path)
        if not path.is_file():
            return None
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            return None

        # Plot recorded metrics 直接绘制已记录指标
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        epochs = [int(row["epoch"]) for row in rows]

        for key in ("train_loss", "validation_loss"):
            axes[0].plot(epochs, [float(row[key]) for row in rows], label=key)
        for key in ("accuracy", "macro_f1"):
            axes[1].plot(epochs, [float(row[key]) for row in rows], label="validation_" + key)
        for axis, title in zip(axes, ("Training and validation loss", "Validation metrics")):
            axis.set(xlabel="Epoch", title=title)
            axis.legend()
        figure.tight_layout()
        figure.savefig(self.directory / "training_curves.png", dpi=160)
        plt.close(figure)
        return {"path": str(path.resolve()), "sha256": self.digest(path)}

    @staticmethod
    def table(rows, columns):
        lines = [
            "| " + " | ".join(columns.values()) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
        ]
        # Show missing values as N/A 缺失指标显示为 N/A
        for row in rows:
            values = []
            for key in columns:
                value = row[key]
                if isinstance(value, float):
                    value = f"{value:.6g}"
                values.append("N/A" if value is None else str(value))
            lines.append("| " + " | ".join(values) + " |")
        return lines

    @staticmethod
    def compare(directories, destination):
        directories = list(map(Path, directories))
        if len(directories) < 2:
            raise ValueError("Comparison requires at least two completed evaluations")

        rows, conditions = [], []
        for directory in directories:
            meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            bench = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
            conditions.append(meta["comparison_conditions"])
            head = bench["classifier"]["latency"]
            full = bench["full_model"]
            rows.append(
                {
                    "model": meta["model"]["target"],
                    "checkpoint_sha256": meta["checkpoint_sha256"],
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "negative_ftr": metrics["negative_ftr"],
                    "head_mean_ms": head["mean_ms"],
                    "head_p95_ms": head["p95_ms"],
                    "full_mean_ms": full["latency"]["mean_ms"],
                    "full_p95_ms": full["latency"]["p95_ms"],
                    "videos_per_second": full["throughput"]["videos_per_second"],
                    "peak_allocated_bytes": full["throughput"]["peak_allocated_bytes"],
                    "classifier_trainable_parameters": bench["classifier_trainable_parameters"],
                    "total_parameters": bench["total_parameters"],
                    "loss": metrics.get("loss"),
                    "macro_roc_auc_ovr": metrics.get("macro_roc_auc_ovr"),
                    "ece": metrics.get("ece"),
                    "miss_rate": metrics.get("miss_rate"),
                    "wrong_action_rate": metrics.get("wrong_action_rate"),
                }
            )
        # Require matching conditions 同一条件才能比较
        if any(item != conditions[0] for item in conditions):
            raise ValueError("Data, preprocessing or inference conditions differ")

        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        ExperimentLog(destination).write_csv("comparison.csv", rows)

        lines = ["# Offline model comparison", "", "## Classification and size", ""]
        lines += EvaluationReport.table(
            rows,
            {
                "model": "Model",
                "accuracy": "Accuracy",
                "macro_f1": "Macro-F1",
                "negative_ftr": "Negative FTR",
                "loss": "Loss",
                "macro_roc_auc_ovr": "Macro ROC-AUC (OvR)",
                "ece": "ECE",
                "miss_rate": "Miss rate",
                "wrong_action_rate": "Wrong action rate",
                "classifier_trainable_parameters": "Trainable head parameters",
                "total_parameters": "Total parameters",
            },
        )

        lines += ["", "## Inference performance", ""]
        lines += EvaluationReport.table(
            rows,
            {
                "model": "Model",
                "head_mean_ms": "Head mean (ms)",
                "head_p95_ms": "Head P95 (ms)",
                "full_mean_ms": "Full mean (ms)",
                "full_p95_ms": "Full P95 (ms)",
                "videos_per_second": "Videos/s",
                "peak_allocated_bytes": "Peak allocated (bytes)",
            },
        )

        lines += [
            "",
            "FTR measures negative clips predicted as control gestures, "
            "not runtime events per minute.",
            "",
            "Sources:",
        ]
        lines.extend(f"- {path.resolve()}" for path in directories)
        (destination / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return destination
