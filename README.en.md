# Gesture Control

[简体中文](README.md) · English

This project classifies Jester video clips into six classes: scroll up, scroll down, zoom in, zoom out, no gesture, and other. GestureMLP and GestureFormer share a frozen MobileNetV3-Small feature extractor and take 16 frames per clip. The project includes training, offline evaluation, camera inference, and desktop controls.

## Setup and data

Run these commands from the project root.

```bash
conda env create -f environment.yml
conda activate gesture-control
```

Extract the Jester V1 frames into `data/20bn-jester-v1/`. Put the official label files `labels.csv`, `train.csv`, `validation.csv`, `test.csv`, and `test-answers.csv` in `data/jester_labels/`. If `data/jester_subset/` is absent, build it with the command below. It preserves the official splits and contains 8,000 training, 1,000 validation, and 1,000 test clips.

```bash
python scripts/build_subset.py
```

## Training, evaluation, and inference

```bash
python scripts/train.py --config configs/train.yaml
python scripts/train.py --config configs/train_former.yaml
python scripts/evaluate.py --config configs/evaluate.yaml
python scripts/infer_camera.py --checkpoint artifacts/results/gesture_former/best.pth
```

The training commands run GestureMLP and GestureFormer, respectively, and save the best checkpoints by validation Macro-F1. Evaluation defaults to the GestureMLP checkpoint and validation split. Use `--checkpoint` to select another checkpoint. Set `split: test` in the [evaluation config](configs/evaluate.yaml) to evaluate the test split. Outputs are saved under `artifacts/results/`.

The camera command prints six class probabilities. The [desktop control module](src/gesture_control/control/) provides scrolling and zooming.
