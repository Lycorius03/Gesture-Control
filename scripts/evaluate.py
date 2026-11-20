import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.evaluation import EvaluationConfig, Evaluator
from gesture_control.evaluation.report import EvaluationReport


def main():
    parser = argparse.ArgumentParser(description="Evaluate or compare gesture classifiers")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--config", type=Path)
    mode.add_argument("--compare", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Override the configured best.pth")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    # Compare saved runs 读取已有评测结果
    if args.compare:
        if args.checkpoint is not None:
            parser.error("--checkpoint requires evaluation mode")
        if args.output is None:
            parser.error("--compare requires --output pointing to a new directory")
        print(EvaluationReport.compare(args.compare, args.output))
    else:
        if args.output is not None:
            parser.error("Set output_dir in the evaluation config")
        config = EvaluationConfig.load(args.config or PROJECT / "configs/evaluate.yaml", PROJECT)
        if args.checkpoint is not None:
            config.checkpoint = str((PROJECT / args.checkpoint).resolve())
        print(Evaluator(config).run())


if __name__ == "__main__":
    main()
