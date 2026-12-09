import numpy as np
import torch

from .metrics import EvaluationMetrics


TRIALS = 10
METRICS = ("accuracy", "macro_f1", "reverse_action_rate")


def frame_orders(samples, frame_count, seed, device):
    orders = []
    for trial in range(TRIALS):
        permutations = []
        for sample in samples:
            trial_seed = seed + int(sample["video_id"]) + 1_000_003 * trial
            generator = torch.Generator().manual_seed(trial_seed)
            permutations.append(torch.randperm(frame_count, generator=generator))
        orders.append(torch.stack(permutations).to(device))

    reverse = torch.arange(frame_count - 1, -1, -1, device=device)
    orders.append(reverse.expand(len(samples), -1))
    return orders


def summarize_temporal(targets, predictions, baseline, seed):
    rows = []

    def row(condition, trial, scores):
        result = {"condition": condition, "trial": trial, "seed": seed}
        for key in METRICS:
            value = scores[key]
            result[key] = value
            result[f"{key}_delta"] = value - baseline[key] if value is not None else None
        for key in ("accuracy", "macro_f1"):
            result[f"{key}_relative_drop"] = (
                (baseline[key] - scores[key]) / baseline[key] if baseline[key] else None
            )
        return result

    rows.append(row("ordered", None, baseline))
    for trial, predicted in enumerate(predictions, start=1):
        condition = "shuffle" if trial <= TRIALS else "reverse"
        scores = EvaluationMetrics.compute(targets, predicted)
        rows.append(row(condition, trial if condition == "shuffle" else None, scores))

    shuffled = rows[1:1 + TRIALS]
    means, deviations = {}, {}
    for key in METRICS:
        values = [item[key] for item in shuffled]
        means[key] = float(np.mean(values)) if values[0] is not None else None
        deviations[f"{key}_std"] = float(np.std(values, ddof=1)) if values[0] is not None else None
    rows.append({**row("shuffle_mean", None, means), **deviations, "repeats": TRIALS})
    return rows
