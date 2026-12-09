import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from gesture_recognition.data.catalog import JesterCatalog


class EvaluationMetrics:
    CLASSES = list(JesterCatalog.TARGET_CLASSES)
    ACTIONS = [0, 1, 2, 3]
    OPPOSITES = [1, 0, 3, 2]
    ECE_BINS = 15

    @classmethod
    def compute(cls, targets, predictions, log_probabilities=None, probabilities=None):
        targets, predictions = np.asarray(targets), np.asarray(predictions)
        labels = np.arange(len(cls.CLASSES))

        if targets.ndim != 1 or not targets.size or targets.shape != predictions.shape:
            raise ValueError("Expected equal, nonempty label vectors")
        if not np.isin(targets, labels).all() or not np.isin(predictions, labels).all():
            raise ValueError("Class IDs are outside the evaluation label set")
        targets = targets.astype(np.intp, copy=False)

        precision, recall, f1, support = precision_recall_fscore_support(
            targets,
            predictions,
            labels=labels,
            zero_division=0,
        )

        # Classes 4 and 5 are outside the target gesture group.
        negative = ~np.isin(targets, cls.ACTIONS)
        predicted_action = np.isin(predictions, cls.ACTIONS)
        # Action predicted on a negative clip 将非指令视频判成指令算一次误触
        false_triggers = int((negative & predicted_action).sum())
        count = int(negative.sum())

        matrix = confusion_matrix(targets, predictions, labels=labels)
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix, row_totals, out=np.zeros_like(matrix, dtype=float), where=row_totals > 0
        )

        active = ~negative
        misses = (active & ~predicted_action).sum()
        wrong = (active & predicted_action & (predictions != targets)).sum()
        reverse = (predictions[active] == np.asarray(cls.OPPOSITES)[targets[active]]).sum()
        action_samples = int(active.sum())

        result = {
            "samples": int(targets.size),
            "accuracy": float(accuracy_score(targets, predictions)),
            "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(recall[support > 0].mean()),
            "command_macro_recall": float(recall[cls.ACTIONS].mean()),
            "per_class": {
                name: {
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(support[i]),
                }
                for i, name in enumerate(cls.CLASSES)
            },
            "confusion_matrix": matrix.tolist(),
            "normalized_confusion_matrix": normalized.tolist(),
            "negative_samples": count,
            "false_triggers": false_triggers,
            # False-trigger rate on negative clips.
            # 非指令视频中的误触比例，无此类视频时留空
            "negative_ftr": false_triggers / count if count else None,
            "action_samples": action_samples,
            "miss_rate": float(misses / action_samples) if action_samples else None,
            "wrong_action_rate": float(wrong / action_samples) if action_samples else None,
            "reverse_action_rate": float(reverse / action_samples) if action_samples else None,
        }
        for average in ("micro", "weighted"):
            scores = precision_recall_fscore_support(
                targets, predictions, labels=labels, average=average, zero_division=0
            )
            for name, value in zip(("precision", "recall", "f1"), scores):
                result[f"{average}_{name}"] = float(value)

        for i in cls.ACTIONS:
            row = result["per_class"][cls.CLASSES[i]]
            row.update(
                missed_as_negative=int(matrix[i, len(cls.ACTIONS):].sum()),
                wrong_action=int(matrix[i, cls.ACTIONS].sum() - matrix[i, i]),
                reversed_action=int(matrix[i, cls.OPPOSITES[i]]),
                false_triggers=int(matrix[len(cls.ACTIONS):, i].sum()),
            )
        if probabilities is not None:
            result.update(cls.score_metrics(targets, predictions, log_probabilities, probabilities, support))
        return result

    @staticmethod
    def log_probabilities(logits):
        scores = np.asarray(logits, dtype=np.float64)
        scores = scores - scores.max(axis=1, keepdims=True)
        return scores - np.logaddexp.reduce(scores, axis=1, keepdims=True)

    @classmethod
    def score_metrics(cls, targets, predictions, log_probabilities, probabilities, support):
        confidence = probabilities.max(axis=1)
        bins = np.minimum((confidence * cls.ECE_BINS).astype(int), cls.ECE_BINS - 1)
        gaps = np.bincount(
            bins, weights=(targets == predictions) - confidence, minlength=cls.ECE_BINS
        )

        auc = None
        if np.all(support > 0):
            auc = float(roc_auc_score(
                targets, probabilities, average="macro", multi_class="ovr"
            ))
        return {
            "loss": float(-log_probabilities[np.arange(len(targets)), targets].mean()),
            "macro_roc_auc_ovr": auc,
            "ece": float(np.abs(gaps).sum() / len(targets)),
            "ece_bins": cls.ECE_BINS,
        }

    @classmethod
    def threshold_sweep(cls, targets, predictions, probabilities):
        targets = np.asarray(targets)
        predictions = np.asarray(predictions)
        confidence = probabilities.max(axis=1)
        active = np.isin(targets, cls.ACTIONS)
        predicted_action = np.isin(predictions, cls.ACTIONS)
        correct = predictions == targets
        active_count = int(active.sum())
        negative_count = len(targets) - active_count

        rows = []
        for threshold in np.linspace(0, 1, 21):
            confident = confidence >= threshold
            accepted = predicted_action & confident
            misses = int((active & ~accepted).sum())
            wrong = int((active & accepted & ~correct).sum())
            false_triggers = int((~active & accepted).sum())
            correct_actions = int((active & accepted & correct).sum())
            accepted_count = int(accepted.sum())
            rows.append({
                "threshold": float(threshold),
                "miss_rate": misses / active_count if active_count else None,
                "wrong_action_rate": wrong / active_count if active_count else None,
                "negative_ftr": false_triggers / negative_count if negative_count else None,
                "confidence_rejection_rate": float((~confident).mean()),
                "no_trigger_rate": float((~accepted).mean()),
                "selective_accuracy": float(correct[confident].mean()) if confident.any() else None,
                "command_precision": correct_actions / accepted_count if accepted_count else None,
                "command_recall": correct_actions / active_count if active_count else None,
            })
        return rows
