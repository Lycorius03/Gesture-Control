# Dynamic Gesture Recognition and Web Control

[简体中文](README.md)

The system recognizes six actions in short video clips: swipe up, swipe down, zoom in, zoom out, no gesture, and other. A local Streamlit demo turns the two swipe gestures into page scrolling. The project compares GestureMLP with GestureFormer on the same inputs to study the effect of temporal modeling.

## Run the demo

Run these commands from the repository root. Skip the first command if the `gesture-control` environment already exists.

```bash
conda env create -f environment.yml
conda activate gesture-control
python -m pip install -r streamlit_demo/requirements.txt
python -m streamlit run streamlit_demo/app.py
```

Open the [local dashboard](http://127.0.0.1:8501) to explore the models, results, and inference benchmarks. On a Windows computer with a connected camera, enable the gesture control switch. Swipe up to scroll down or swipe down to scroll up.

## Method and results

The system uniformly samples 16 frames per clip and encodes each frame with a frozen MobileNetV3-Small. GestureMLP flattens the frame features before classification. GestureFormer models their temporal relationships with learned position embeddings and self-attention. Both models train on a Jester subset first, then continue training on the expanded split.

The table compares Stage 2 checkpoints on the same 14,727 Jester test clips using CUDA BF16 AMP. The number after GestureFormer is its attention dropout.

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| GestureMLP | 76.49% | 71.30% |
| GestureFormer 0.0 | **84.17%** | **80.77%** |
| GestureFormer 0.05 | 83.67% | 80.37% |

Other experiments cover [frame-order ablation](artifacts/results/evaluation/temporal_ablation.csv), [cross-dataset evaluation on IPN-Hand](artifacts/results/evaluation/metrics.csv), and [CPU and GPU inference benchmarks](artifacts/results/evaluation/benchmark.csv).

## Checkpoints and reproduction

The repository includes three `best.pth` checkpoints per stage, selected by validation Macro-F1. The live demo uses [Stage 2 GestureFormer 0.0](artifacts/results/stage2_full_jester_15ep/gesture_former_0_0/best.pth).

- [Stage 1](artifacts/results) · `gesture_mlp`, `gesture_former_0_0`, and `gesture_former_0_05`
- [Stage 2](artifacts/results/stage2_full_jester_15ep) · The same three models, trained for another 15 epochs

To rerun evaluation with the published weights, prepare `data/jester_subset/`, `data/jester_stage2/`, `data/ipn-hand/`, and the IPN-Hand clip index at `artifacts/results/ipn_hand/index/manifest.csv`. See [evaluate.yaml](configs/evaluate.yaml) for evaluation settings.

```bash
python scripts/evaluate.py --output artifacts/results/evaluation_rerun
```

The training entry points are [Stage 1](scripts/train.py) and [Stage 2](scripts/train_stage2.py), with settings in [configs/](configs/). Use fresh output directories for training reruns to preserve the published checkpoints.
