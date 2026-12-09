import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_recognition.data.dataset import JesterDataset
from gesture_recognition.data.ipn_hand import read_csv
from gesture_recognition.evaluation import matrix


class TinyJester(JesterDataset):
    def __init__(self, root, split):
        super().__init__(root, split)
        self.samples = self.samples[:2]


class EvaluationIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the evaluation matrix")
    def test_matrix_with_pretrained_checkpoints_and_real_clips(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("CUDA BF16 is unavailable")
        segments = read_csv(PROJECT / matrix.IPN_INDEX / "manifest.csv")[:2]

        settings = matrix.EvaluationSettings(
            batch_size=1, benchmark_batch_size=2, warmup=1, repeats=2, cpu_threads=2
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "evaluation"
            with (
                patch.object(matrix, "JesterDataset", TinyJester),
                patch.object(matrix, "read_csv", return_value=segments),
            ):
                matrix.run_matrix(PROJECT, output, settings)

            expected = {
                "metrics", "class_metrics", "confusion_matrix", "predictions",
                "threshold_analysis", "temporal_ablation", "benchmark",
            }
            self.assertEqual({path.name for path in output.iterdir()},
                             {name + ".csv" for name in expected})
            tables = {name: read_csv(output / f"{name}.csv") for name in expected}
            self.assertEqual(len(tables["metrics"]), 18)
            self.assertEqual(len({row["checkpoint"] for row in tables["metrics"]}), 6)
            self.assertEqual(len(tables["predictions"]), 36)
            self.assertEqual(len(tables["threshold_analysis"]), 18 * 21)
            self.assertEqual(len(tables["temporal_ablation"]), 12 * 13)
            self.assertEqual(len(tables["confusion_matrix"]), 12 * 36 + 6 * 25)

            predictions = tables["predictions"]
            self.assertTrue(all(row["p5_non_command"] for row in predictions if row["dataset"] == "ipn_hand"))
            self.assertTrue(all(row["precision"] == "bf16_amp" for row in predictions))

            benchmarks = tables["benchmark"]
            static = [row for row in benchmarks if row["record"] == "complexity"]
            self.assertEqual(len(static), 4)
            self.assertTrue(all(int(row["flops"]) > 0 for row in static))
            cpu = [row for row in benchmarks if row["device"] == "cpu" and row["record"] == "timing"]
            self.assertEqual(len(cpu), 6)
            self.assertTrue(all(
                row["checkpoint_stage"] == "2" and row["batch_size"] == "1"
                and row["scope"] == "full_model" and row["precision"] == "fp32"
                and int(row["cpu_peak_rss_bytes"]) > 0 for row in cpu
            ))
            gpu = [row for row in benchmarks if row["device"] == "cuda"]
            self.assertEqual(len(gpu), 48)
            self.assertTrue(all(int(row["peak_allocated_bytes"]) > 0 for row in gpu))


if __name__ == "__main__":
    unittest.main()
