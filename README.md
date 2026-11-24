# 手势识别与控制

简体中文 · [English](README.en.md)

基于 Jester 视频数据集识别六类动作，包括向上滚动、向下滚动、放大、缩小、无手势和其他动作。GestureMLP 和 GestureFormer 共用冻结的 MobileNetV3-Small 特征提取器，每次处理 16 帧。项目包含模型训练与离线评估。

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

## 训练与评估

```bash
python scripts/train.py --config configs/train.yaml
python scripts/train.py --config configs/train_former.yaml
python scripts/evaluate.py --config configs/evaluate.yaml
```

两条训练命令分别训练 GestureMLP 和 GestureFormer，按验证集 Macro-F1 保存最优权重。评估默认读取 GestureMLP 权重并使用验证集。可通过 `--checkpoint` 指定其他权重，也可在 [评估配置](configs/evaluate.yaml) 中设置 `split: test` 来评估测试集。训练和评估结果保存在 `artifacts/results/`。

### 离线评估结果

- `metrics.json` 保留原有分类指标和原始混淆矩阵，新增按真实类别归一化的矩阵、平均交叉熵（`split: test` 时为 Test Loss）、六类宏平均 OvR ROC-AUC、15 个等宽区间的最高置信度 ECE，以及有效手势的漏识别率、错误动作识别率和反向手势预测比例。
- `threshold_sensitivity.csv` 和同名图按 0.05 的步长扫描置信度阈值。真实有效手势被判为非指令或被阈值抑制时计为漏识别。真实有效手势被接受为另一指令时计为错误动作。负类误触发率以真实非指令视频为分母。
- `temporal_ablation` 复用同一批样本的逐帧特征，评估原始帧序、10 次可复现的全帧乱序和完全逆序。`temporal_trials.csv` 保存每次的 Accuracy、Macro-F1 和反向手势预测比例，`metrics.json` 中的 `temporal_ablation` 保存乱序的均值和样本标准差。反向手势指上下滚动互判或放大缩小互判，以真实有效手势总数为分母。
- `extended_benchmark` 在 `benchmark.json` 追加每段 16 帧视频的理论 FLOPs / MACs、模型权重序列化体积、独立 CPU 进程的峰值 RSS，以及同一 GPU 上的 FP32 与 FP16 AMP 延迟和吞吐量。FLOPs 按框架计数器覆盖的乘加算子统计，每次 MAC 计为 2 FLOPs。CPU 峰值包含进程启动、加载权重和一次前向。
