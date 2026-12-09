import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.dont_write_bytecode = True

import yaml

from gesture_recognition.evaluation.matrix import RESULTS, EvaluationSettings, run_matrix


def main():
    parser = argparse.ArgumentParser(description="Evaluate six checkpoints across three test datasets")
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/evaluate.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT / RESULTS / "evaluation")
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a new evaluation output directory: {output}")
    with args.config.open(encoding="utf-8") as stream:
        settings = EvaluationSettings(**yaml.safe_load(stream))
    run_matrix(PROJECT, output, settings)


if __name__ == "__main__":
    main()
