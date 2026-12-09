from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

from gesture_recognition.data.catalog import JesterCatalog
from gesture_recognition.data.ipn_hand import CLASSES as IPN_CLASSES


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts/results"
EVALUATION = RESULTS / "evaluation"
DATASETS = {1: ROOT / "data/jester_subset", 2: ROOT / "data/jester_stage2"}
TESTS = {"jester_stage1_test": "Jester 子集测试集", "jester_stage2_test": "Jester 全量测试集"}
CLASSES = JesterCatalog.TARGET_CLASSES
CLASS_LABELS = {
    "scroll_down": "手向上挥动", "scroll_up": "手向下挥动",
    "zoom_in": "放大", "zoom_out": "缩小", "no_gesture": "无手势", "other": "其他",
    "swipe_up": "手向上挥动", "swipe_down": "手向下挥动", "non_command": "非目标动作",
}
MODELS = {
    "gesture_mlp": "GestureMLP",
    "gesture_former_0_0": "GestureFormer-0.0",
    "gesture_former_0_05": "GestureFormer-0.05",
}
BASELINE, DEFAULT, _ = MODELS
INFERENCE_MODELS = {BASELINE: MODELS[BASELINE], DEFAULT: "Gestrueformer"}
PRECISIONS = {"fp32": "FP32", "fp16_amp": "FP16 AMP", "bf16_amp": "BF16 AMP"}


@st.cache_data(show_spinner=False)
def read_csv(path, modified):
    return pd.read_csv(path)


def csv(path):
    return read_csv(path, path.stat().st_mtime_ns)


def evaluation(name):
    return csv(EVALUATION / f"{name}.csv")


def run_dir(stage, model):
    if stage == 1:
        return RESULTS / model
    config = yaml.safe_load((ROOT / "configs/train_stage2.yaml").read_text(encoding="utf-8"))
    return ROOT / config["output_dir"] / model


def metrics(stage, dataset):
    table = evaluation("metrics")
    return table[(table.checkpoint_stage == stage) & (table.dataset == dataset)].set_index("model")


def benchmark():
    table = evaluation("benchmark").query("scope == 'full_model'")
    return table[table.record.eq("complexity") | table.model.isin(INFERENCE_MODELS)]


def complexity():
    table = benchmark()
    models = table.loc[table.record == "timing", ["model", "architecture"]].drop_duplicates()
    return models.merge(table[table.record == "complexity"], on="architecture",
                        suffixes=("", "_record")).set_index("model")


def timings(stage, device):
    return benchmark().query("checkpoint_stage == @stage and device == @device and record == 'timing'")


def confusion(stage, dataset, model, precision):
    table = evaluation("confusion_matrix")
    rows = table.query("checkpoint_stage == @stage and dataset == @dataset and model == @model "
                       "and precision == @precision")
    return rows.pivot(index="true_label", columns="predicted_label", values="count").loc[CLASSES, CLASSES]


def class_scores(matrix):
    counts = matrix.to_numpy()
    tp = np.diag(counts)
    positives = counts.sum(axis=1)
    negatives = counts.sum() - positives
    called = counts.sum(axis=0)
    return pd.DataFrame({
        "Precision": tp / called,
        "Recall": tp / positives,
        "F1-score": 2 * tp / (positives + called),
        "Specificity": 1 - (called - tp) / negatives,
    }, index=matrix.index)


def mean_roc(curves):
    # Preserve both endpoints of vertical ROC steps at their original FPR.
    grid = np.unique(np.concatenate([x for x, _ in curves]))
    left, right = np.zeros_like(grid), np.zeros_like(grid)
    for x, y in curves:
        knots, first, count = np.unique(x, return_index=True, return_counts=True)
        lo, hi = y[first], y[first + count - 1]
        high = np.searchsorted(knots, grid).clip(1, len(knots) - 1)
        low = high - 1
        weight = (grid - knots[low]) / (knots[high] - knots[low])
        between = hi[low] + weight * (lo[high] - hi[low])
        left += np.where(grid == 0, lo[0], between)
        right += np.where(grid == 0, hi[0], np.where(grid == knots[high], hi[high], between))
    return np.repeat(grid, 2), np.column_stack((left, right)).ravel() / len(curves)


@st.cache_data(show_spinner=False, max_entries=24)
def curve_data(stage, dataset, precision, modified):
    path = EVALUATION / "predictions.csv"
    classes, prefix = (IPN_CLASSES, "p5") if dataset == "ipn_hand" else (CLASSES, "p6")
    probabilities = [f"{prefix}_{name}" for name in classes]
    keys = ["model", "checkpoint_stage", "dataset", "precision", "true_label"]
    table = pd.read_csv(path, usecols=keys + probabilities)
    table = table.query("checkpoint_stage == @stage and dataset == @dataset and precision == @precision")
    result = {}
    for model, rows in table.groupby("model"):
        scores = {}
        for label, field in zip(classes, probabilities):
            actual, probability = rows.true_label == label, rows[field]
            fpr, tpr, _ = roc_curve(actual, probability)
            ppv, recall, _ = precision_recall_curve(actual, probability)
            scores[label] = {
                "roc": (fpr, tpr), "pr": (recall[::-1], ppv[::-1]),
                "auc": auc(fpr, tpr), "ap": average_precision_score(actual, probability),
            }
        parts = list(scores.values())
        recall_grid = np.unique(np.concatenate([part["pr"][0] for part in parts]))
        # PR uses empirical steps so the curve integral matches average precision.
        precision_mean = np.mean([
            ppv[np.searchsorted(recall, recall_grid)] for recall, ppv in (p["pr"] for p in parts)
        ], axis=0)
        scores["Macro-average"] = {
            "roc": mean_roc([part["roc"] for part in parts]), "pr": (recall_grid, precision_mean),
            "auc": np.mean([part["auc"] for part in parts]), "ap": np.mean([part["ap"] for part in parts]),
        }
        result[model] = scores
    return result


def curves(stage, dataset, precision):
    return curve_data(stage, dataset, precision, (EVALUATION / "predictions.csv").stat().st_mtime_ns)
