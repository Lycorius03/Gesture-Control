import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.data.ipn_hand import EXPECTED_SEGMENTS, build_manifest, read_csv


def main():
    parser = argparse.ArgumentParser(description="Jester to IPN Hand zero-shot evaluation")
    parser.add_argument("stage", choices=("index", "evaluate"), nargs="?", default="evaluate")
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data/ipn-hand")
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/results/ipn_hand")
    parser.add_argument("--checkpoint-root", type=Path, default=PROJECT / "artifacts/results")
    parser.add_argument("--jester-root", type=Path, default=PROJECT / "data/jester_subset")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    root, output = args.data_root.resolve(), args.output.resolve()
    if not root.is_dir() or output.is_relative_to(root):
        parser.error("Use an existing IPN Hand data root and an output outside that root")

    index = output / "index"
    destination = output / "evaluation"
    if args.stage == "index" and index.exists():
        parser.error("Index already exists. Choose a new --output to rebuild it.")
    if args.stage == "evaluate" and destination.exists():
        parser.error("Evaluation already exists. Choose a new --output for another run.")

    manifest_path = index / "manifest.csv"
    if manifest_path.is_file():
        manifest = read_csv(manifest_path)
    else:
        manifest = build_manifest(root, index)
    available = sum(row["status"] == "available" for row in manifest)
    print(f"{available:,}/{EXPECTED_SEGMENTS:,} available; manifest: {manifest_path}", flush=True)

    if args.stage == "evaluate":
        from gesture_control.evaluation.ipn_hand import evaluate

        with TemporaryDirectory(prefix=".ipn_hand_", dir=output) as temporary:
            staging = Path(temporary) / "evaluation"
            staging.mkdir()
            evaluate(root, manifest_path, manifest, args, staging)
            staging.rename(destination)
        print(destination)


if __name__ == "__main__":
    main()
