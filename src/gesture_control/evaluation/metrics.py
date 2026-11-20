import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from gesture_control.data.catalog import JesterCatalog


class EvaluationMetrics:
    CLASSES = list(JesterCatalog.TARGET_CLASSES)

    @classmethod
    def compute(cls, targets, predictions):
        targets, predictions = np.asarray(targets), np.asarray(predictions)
        labels = np.arange(len(cls.CLASSES))

        if targets.ndim != 1 or not targets.size or targets.shape != predictions.shape:
            raise ValueError("Expected equal, nonempty label vectors")
        if not np.isin(targets, labels).all() or not np.isin(predictions, labels).all():
            raise ValueError("Class IDs must be in [0, 5]")

        precision, recall, f1, support = precision_recall_fscore_support(
            targets,
            predictions,
            labels=labels,
            zero_division=0,
        )

        # Classes 4 and 5 trigger no action 编号 4 和 5 均不触发控制
        negative = np.isin(targets, [4, 5])
        # Action predicted on a negative clip 将非指令视频判成指令算一次误触
        false_triggers = int((negative & np.isin(predictions, [0, 1, 2, 3])).sum())
        count = int(negative.sum())

        return {
            "samples": int(targets.size),
            "accuracy": float(accuracy_score(targets, predictions)),
            "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()),
            "per_class": {
                name: {
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(support[i]),
                }
                for i, name in enumerate(cls.CLASSES)
            },
            "confusion_matrix": confusion_matrix(targets, predictions, labels=labels).tolist(),
            "negative_samples": count,
            "false_triggers": false_triggers,
            # False-trigger rate on negative clips.
            # 非指令视频中的误触比例，无此类视频时留空
            "negative_ftr": false_triggers / count if count else None,
        }
