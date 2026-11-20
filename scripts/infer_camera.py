import argparse
import sys
from contextlib import closing
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.data.catalog import JesterCatalog
from gesture_control.inference import camera_predictions, load_clip_model


def main():
    parser = argparse.ArgumentParser(description="Run gesture inference from a camera")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--window-frames", type=int, default=32)
    args = parser.parse_args()

    model = load_clip_model(PROJECT / args.checkpoint)
    predictions = camera_predictions(
        model, camera_index=args.camera_index, window_frames=args.window_frames
    )
    try:
        with closing(predictions):
            for _, _, probabilities in predictions:
                scores = zip(JesterCatalog.TARGET_CLASSES, probabilities[0].tolist())
                print(" ".join(f"{name}={value:.3f}" for name, value in scores), flush=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
