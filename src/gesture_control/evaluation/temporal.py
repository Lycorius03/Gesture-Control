import numpy as np
import torch

from .metrics import EvaluationMetrics


class TemporalEvaluation:
    TRIALS = 10
    METRICS = ("accuracy", "macro_f1", "reverse_action_rate")

    def __init__(self, seed, exhaustive):
        self.seed = seed
        self.shuffled = [[] for _ in range(self.TRIALS if exhaustive else 1)]
        self.reversed = [] if exhaustive else None

    def collect(self, evaluator, features, targets, samples):
        frame_count = features.shape[1]
        conditions = []
        for trial, rows in enumerate(self.shuffled):
            permutations = []
            for sample in samples:
                seed = self.seed + int(sample["video_id"]) + 1_000_003 * trial
                generator = torch.Generator().manual_seed(seed)
                permutations.append(torch.randperm(frame_count, generator=generator))
            conditions.append((rows, torch.stack(permutations)))

        if self.reversed is not None:
            orders = torch.arange(frame_count - 1, -1, -1).expand(len(samples), -1)
            conditions.append((self.reversed, orders))

        for rows, orders in conditions:
            index = orders.to(features.device).unsqueeze(-1).expand_as(features)
            logits = evaluator.classify(features.gather(1, index))
            rows.extend(evaluator.records(logits, targets, samples, orders))

    def write(self, report, baseline):
        trials = [{
            "condition": "ordered",
            "trial": None,
            **{key: baseline[key] for key in self.METRICS},
        }]
        for trial, rows in enumerate(self.shuffled, start=1):
            trials.append(self.summary_row("shuffle", trial, rows))
        trials.append(self.summary_row("reverse", None, self.reversed))

        statistics = {}
        random_trials = trials[1:-1]
        for key in self.METRICS:
            values = [row[key] for row in random_trials]
            statistics[key] = {
                "mean": float(np.mean(values)) if values[0] is not None else None,
                "std": float(np.std(values, ddof=1)) if values[0] is not None else None,
            }
        report.log.write_csv("temporal_trials.csv", trials)
        report.log.write_json("temporal_metrics.json", {
            "shuffle_trials": len(random_trials),
            "shuffle": statistics,
            "ordered": trials[0],
            "reverse": trials[-1],
        })

    @classmethod
    def summary_row(cls, condition, trial, rows):
        metrics = EvaluationMetrics.compute(
            [row["true_label"] for row in rows], [row["predicted_label"] for row in rows]
        )
        return {
            "condition": condition,
            "trial": trial,
            **{key: metrics[key] for key in cls.METRICS},
        }
