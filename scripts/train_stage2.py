import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_recognition.training.stage2 import MODELS, train_stage2


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the three Stage 2 Jester models")
    parser.add_argument("model", nargs="?", choices=("all", *MODELS), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.resume and args.model == "all":
        parser.error("--resume requires a single Stage 2 model name")
    names = MODELS if args.model == "all" else (args.model,)
    train_stage2(PROJECT, names, resume=args.resume)


if __name__ == "__main__":
    main()
