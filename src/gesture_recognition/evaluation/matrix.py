import csv
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gesture_recognition.data.catalog import JesterCatalog
from gesture_recognition.data.dataset import JesterDataset
from gesture_recognition.data.ipn_hand import read_csv
from gesture_recognition.training.runtime import Reproducibility
from gesture_recognition.training.stage2 import MODELS

from . import ipn_hand
from .benchmark import benchmark
from .evaluator import Checkpoint, Evaluator, predict_batch, share_extractors
from .metrics import EvaluationMetrics
from .temporal import summarize_temporal


RESULTS = Path("artifacts/results")
IPN_ROOT = Path("data/ipn-hand")
IPN_INDEX = RESULTS / "ipn_hand/index"
JESTER = {
    "jester_stage1_test": Path("data/jester_subset"),
    "jester_stage2_test": Path("data/jester_stage2"),
}


@dataclass(frozen=True)
class EvaluationSettings:
    batch_size: int = 8
    num_workers: int = 0
    frame_batch_size: int = 64
    seed: int = 42
    benchmark_batch_size: int = 8
    warmup: int = 20
    repeats: int = 100
    cpu_threads: int = 4

    def __post_init__(self):
        positive = (
            self.batch_size, self.frame_batch_size, self.benchmark_batch_size,
            self.warmup, self.repeats, self.cpu_threads,
        )
        if any(type(value) is not int or value < 1 for value in positive):
            raise ValueError("Batch sizes, warmup, repeats and CPU threads must be positive integers")


def checkpoints(project):
    result_root = project / RESULTS
    roots = (result_root, result_root / "stage2_full_jester_15ep")
    return [
        Checkpoint(stage, model, root / model / "best.pth")
        for stage, root in enumerate(roots, start=1)
        for model in MODELS
    ]


def jester_batches(dataset, settings):
    loader = DataLoader(dataset, batch_size=settings.batch_size, num_workers=settings.num_workers)
    offset = 0
    for videos, targets in loader:
        samples = dataset.samples[offset:offset + len(targets)]
        if targets.tolist() != [int(sample["class_id"]) for sample in samples]:
            raise ValueError("Jester labels do not match the manifest order")
        yield videos, samples
        offset += len(targets)


def classification_rows(logits, samples, metrics, temporal, seed):
    classes = metrics.CLASSES
    if metrics is ipn_hand.IPNHandMetrics:
        raw, mapped = ipn_hand.probabilities(logits)
        raw, probabilities = raw.numpy(), mapped.numpy().astype(np.float64)
        log_probabilities = np.log(np.maximum(probabilities, np.finfo(np.float64).tiny))
        targets = np.array([classes.index(sample["mapped_label"]) for sample in samples])
        predicted = probabilities.argmax(axis=1)
    else:
        log_probabilities = metrics.log_probabilities(logits.numpy())
        raw = probabilities = np.exp(log_probabilities)
        targets = np.array([int(sample["class_id"]) for sample in samples])
        predicted = logits.numpy().argmax(axis=1)

    scores = metrics.compute(targets, predicted, log_probabilities, probabilities)
    class_rows = [
        {"class_id": i, "class_name": name, **scores["per_class"][name]}
        for i, name in enumerate(classes)
    ]
    counts = scores.pop("confusion_matrix")
    normalized = scores.pop("normalized_confusion_matrix")
    scores.pop("per_class")
    confusion = [
        {
            "true_label": actual,
            "predicted_label": prediction,
            "count": counts[i][j],
            "normalized_by_true_class": normalized[i][j],
        }
        for i, actual in enumerate(classes) for j, prediction in enumerate(classes)
    ]
    tables = {
        "metrics": [scores],
        "class_metrics": class_rows,
        "confusion_matrix": confusion,
        "threshold_analysis": metrics.threshold_sweep(targets, predicted, probabilities),
        "predictions": prediction_rows(samples, logits, raw, probabilities, targets, predicted, classes),
    }
    if temporal is not None:
        tables["temporal_ablation"] = summarize_temporal(targets, temporal, scores, seed)
    return tables


def prediction_rows(samples, logits, raw, probabilities, targets, predicted, classes):
    raw_classes = JesterCatalog.TARGET_CLASSES
    is_ipn = classes == ipn_hand.CLASSES
    raw_predictions = raw.argmax(axis=1) if is_ipn else predicted
    empty_p5 = (None,) * len(ipn_hand.CLASSES)
    for i, (sample, scores) in enumerate(zip(samples, logits.tolist())):
        mapped = probabilities[i] if is_ipn else empty_p5
        yield {
            "sample_id": sample.get("sample_id", sample["video_id"]),
            "video_id": sample["video_id"],
            "official_split": sample.get("official_split", "test"),
            "start_frame": sample.get("start_frame"),
            "end_frame": sample.get("end_frame"),
            "original_label": sample["original_label"],
            "true_class_id": targets[i],
            "true_label": classes[targets[i]],
            "predicted_class_id": predicted[i],
            "predicted_label": classes[predicted[i]],
            "raw_predicted_label": raw_classes[raw_predictions[i]],
            **{f"logit_{j}": value for j, value in enumerate(scores)},
            **{f"p6_{name}": value for name, value in zip(raw_classes, raw[i])},
            **{f"p5_{name}": value for name, value in zip(ipn_hand.CLASSES, mapped)},
        }


def evaluate_dataset(name, batches, evaluators, sample_count, temporal_seed):
    logits = [[] for _ in evaluators]
    temporal = [[] for _ in evaluators]
    samples = []
    for videos, records in batches:
        outputs = predict_batch(evaluators, videos, records, temporal_seed)
        for i, (scores, ablations) in enumerate(outputs):
            logits[i].append(scores)
            if ablations is not None:
                temporal[i].append(ablations)
        samples.extend(records)

    if len(samples) != sample_count:
        raise ValueError(f"Incomplete prediction set for {name}")

    metric_set = ipn_hand.IPNHandMetrics if temporal_seed is None else EvaluationMetrics
    for evaluator, scores, ablations in zip(evaluators, logits, temporal):
        trials = torch.cat(ablations, dim=1).numpy() if ablations else None
        tables = classification_rows(torch.cat(scores), samples, metric_set, trials, temporal_seed)
        yield evaluator, tables


def write_rows(tables, output, writers, stack):
    for name, rows in tables.items():
        if name not in writers:
            if isinstance(rows, list):
                columns = list(dict.fromkeys(key for row in rows for key in row))
            else:
                first = next(rows)
                columns = list(first)
                rows = chain((first,), rows)
            stream = stack.enter_context((output / f"{name}.csv").open("x", encoding="utf-8", newline=""))
            writer = writers[name] = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
        writers[name].writerows(rows)


def run_matrix(project, output, settings):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The classification matrix requires a CUDA device with BF16 support")
    torch.set_num_threads(settings.cpu_threads)
    Reproducibility.setup(settings.seed)
    device = torch.device("cuda")
    inventory = checkpoints(project)

    jester = {}
    for name, relative in JESTER.items():
        root = project / relative
        JesterCatalog.check_subset_classes(root)
        jester[name] = JesterDataset(root, "test")

    datasets = [
        (name, jester_batches(dataset, settings), len(dataset), settings.seed)
        for name, dataset in jester.items()
    ]
    samples = read_csv(project / IPN_INDEX / "manifest.csv")
    if not samples:
        raise ValueError("IPN Hand evaluation index is empty")
    batches = ipn_hand.batches(project / IPN_ROOT, samples, settings.batch_size)
    datasets.append(("ipn_hand", batches, len(samples), None))

    output.mkdir(parents=True, exist_ok=False)
    writers = {}
    try:
        with ExitStack() as stack:
            evaluators = [Evaluator(item, device, settings.frame_batch_size) for item in inventory]
            share_extractors(evaluators)
            for name, batches, count, seed in datasets:
                for evaluator, tables in evaluate_dataset(name, batches, evaluators, count, seed):
                    key = {
                        "model": evaluator.identity["model"],
                        "checkpoint_stage": evaluator.identity["checkpoint_stage"],
                        "dataset": name,
                        "device": str(device),
                        "precision": "bf16_amp",
                    }
                    tables["metrics"][0].update(
                        evaluator.identity,
                        architecture=evaluator.architecture,
                        batch_size=settings.batch_size, frame_batch_size=settings.frame_batch_size,
                    )
                    for table, rows in tables.items():
                        if isinstance(rows, list):
                            tables[table] = [{**key, **row} for row in rows]
                        else:
                            tables[table] = ({**key, **row} for row in rows)
                    write_rows(tables, output, writers, stack)
            del evaluators, evaluator
            torch.cuda.empty_cache()
            benchmark_name = "jester_stage2_test"
            rows = benchmark(inventory, benchmark_name, jester[benchmark_name], settings)
            write_rows({"benchmark": rows}, output, writers, stack)
    except BaseException:
        for name in writers:
            (output / f"{name}.csv").unlink()
        output.rmdir()
        raise
