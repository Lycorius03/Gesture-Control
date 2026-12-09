# Dynamic Gesture Recognition

[简体中文](README.md) · English

GestureMLP and GestureFormer classify 16-frame video clips into six gesture classes using a shared frozen MobileNetV3-Small encoder. The project covers Jester preprocessing, two-stage training, offline classification, temporal ablation, cross-dataset evaluation, and inference benchmarking.

## Layout

| Path | Contents |
| --- | --- |
| `src/gesture_recognition/data/` | Jester mapping, subset construction, clip loading and preprocessing, and IPN-Hand clip decoding |
| `src/gesture_recognition/features/`, `models/` | MobileNetV3-Small feature extraction and gesture classifiers |
| `src/gesture_recognition/training/`, `evaluation/` | Two-stage training, offline evaluation, and benchmarks |
| `configs/`, `scripts/` | Experiment settings and command-line entry points |
| `streamlit_demo/`, `.streamlit/` | Streamlit pages and theme |
| `src/gesture_control/` | Local camera gesture control and dashboard switch |
| `tests/` | Data, model, training, and evaluation tests |
| `data/`, `artifacts/results/` | Local datasets, checkpoints, and results, ignored by Git |

## Setup and data

From the repository root, create the environment if needed and activate it.

```bash
conda env create -f environment.yml
conda activate gesture-control
```

Place the raw Jester V1 frames in `data/20bn-jester-v1/` and the official `labels.csv`, `train.csv`, `validation.csv`, `test.csv`, and `test-answers.csv` files in `data/jester_labels/`. Run `python scripts/build_subset.py` if `data/jester_subset/` is missing. The Stage 1 subset preserves the official splits and contains 8,000 training, 1,000 validation, and 1,000 test clips. Sampling selects 16 equally spaced frame indices with integer `linspace`, including both endpoints.

Stage 2 reads `data/jester_stage2/`. Its sampling records and preparation rules are in `sampling.csv` and `verification.json` in that directory.

Class IDs follow this order: `scroll_down`, `scroll_up`, `zoom_in`, `zoom_out`, `no_gesture`, and `other`. The original Jester mapping assigns upward hand motion to `scroll_down` and downward hand motion to `scroll_up`.

## Training

```bash
python scripts/train.py --config configs/train.yaml
python scripts/train.py --config configs/train_former.yaml
python scripts/train_stage2.py all
```

Stage 1 trains the classifier on the subset. Stage 2 initializes from the corresponding Stage 1 `artifacts/results/<model>/best.pth` and trains on the expanded Jester set. The model IDs are `gesture_mlp`, `gesture_former_0_0`, and `gesture_former_0_05`. The Stage 2 Transformer variants use attention dropout of 0.0 and 0.05. Validation Macro-F1 selects `best.pth`, and `last.pth` supports `--resume`. Stage 2 resume takes a single model ID.

Set a fresh `output_dir` in the selected configuration for a rerun. The formal Stage 2 records are in `artifacts/results/stage2_full_jester_15ep/`. The archived Stage 1 Transformer variants used the same configuration target, with attention dropout supplied by the model source at the time.

When loading archived configs and checkpoints, the training configuration resolves historical model paths to the `gesture_recognition` package. The archived files can be used as-is.

## Offline evaluation

```bash
python scripts/evaluate.py --output artifacts/results/evaluation_rerun
```

The formal CUDA BF16 AMP evaluation covers all six checkpoints on both Jester test sets and IPN-Hand. The IPN-Hand video root is `data/ipn-hand/`, and its clip list is `artifacts/results/ipn_hand/index/manifest.csv`. Evaluation maps `scroll_down` to `swipe_up` and `scroll_up` to `swipe_down`. The five-class predictions and loss use the sum of `no_gesture` and `other` probabilities as `non_command`.

The existing results are in `artifacts/results/evaluation/`. Use a fresh output path and see [evaluate.yaml](configs/evaluate.yaml) for the run settings. The CSVs include accuracy, Macro-F1, loss, per-class scores and confusion matrices, predictions for ROC and precision–recall curves, confidence sweeps, temporal ablations, and CPU/GPU inference benchmarks. Clip-level NFTR measures target-gesture predictions among true non-target clips.

## Streamlit dashboard

```bash
conda activate gesture-control
python -m pip install -r streamlit_demo/requirements.txt
python -m streamlit run streamlit_demo/app.py
```

The dashboard has three pages for the project overview, methodology, and experimental results. The results page includes an inference-performance tab. The dashboard reads the existing local Jester manifests, training histories, and evaluation CSVs.

On the Windows computer with the camera attached, open the local dashboard and turn on the gesture control switch. Swiping up scrolls the page down, and swiping down scrolls it up. Turning off the switch or closing the browser tab releases the camera. The controller uses `artifacts/results/stage2_full_jester_15ep/gesture_former_0_0/best.pth`. The model retains all six recognition classes, and the dashboard acts on vertical scrolling commands only.
