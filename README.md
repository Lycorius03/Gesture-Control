# 手势识别与控制

简体中文 · [English](README.en.md)

基于 Jester 视频数据集识别六类动作，包括向上滚动、向下滚动、放大、缩小、无手势和其他动作。GestureMLP 和 GestureFormer 共用冻结的 MobileNetV3-Small 特征提取器，每次处理 16 帧。项目包含模型训练、离线评估、摄像头推理和桌面控制模块。

## 环境与数据

在项目根目录运行以下命令。

```bash
conda env create -f environment.yml
conda activate gesture-control
```

将 Jester V1 原始帧解压到 `data/20bn-jester-v1/`，将官方标签文件 `labels.csv`、`train.csv`、`validation.csv`、`test.csv` 和 `test-answers.csv` 放入 `data/jester_labels/`。运行以下命令生成子集，已有 `data/jester_subset/` 时可跳过。子集沿用官方划分，包含 8,000 个训练样本、1,000 个验证样本和 1,000 个测试样本。

```bash
python scripts/build_subset.py
```

## 训练、评估与推理

```bash
python scripts/train.py --config configs/train.yaml
python scripts/train.py --config configs/train_former.yaml
python scripts/evaluate.py --config configs/evaluate.yaml
python scripts/infer_camera.py --checkpoint artifacts/results/gesture_former/best.pth
```

两条训练命令分别训练 GestureMLP 和 GestureFormer，按验证集 Macro-F1 保存最优权重。评估默认读取 GestureMLP 权重并使用验证集。可通过 `--checkpoint` 指定其他权重，也可在 [评估配置](configs/evaluate.yaml) 中设置 `split: test` 来评估测试集。训练和评估结果保存在 `artifacts/results/`。

摄像头命令输出六类概率。[桌面控制模块](src/gesture_control/control/) 提供滚动和缩放动作。
