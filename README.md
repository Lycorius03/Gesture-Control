# 动态手势识别与网页控制

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](environment.yml)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)
[![演示界面 Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](#运行演示)
[![骨干网络 MobileNetV3-Small](https://img.shields.io/badge/Backbone-MobileNetV3--Small-2563EB?style=flat-square)](#方法与结果)
[![数据集 20BN-Jester 与 IPN-Hand](https://img.shields.io/badge/Datasets-20BN--Jester_%2B_IPN--Hand-2E7D32?style=flat-square)](#数据集)
[![Jester 六分类测试准确率 84.17%](https://img.shields.io/badge/Jester_Accuracy-84.17%25-0074B8?style=flat-square)](#方法与结果)

[English](README.en.md)

系统从短视频识别六类动作（上挥、下挥、放大、缩小、无手势和其他），并在本机 Streamlit 页面上把上挥和下挥转换为滚动操作。项目用同一套输入比较 GestureMLP 与 GestureFormer，检验时序建模对识别的影响。

## 数据集

**20BN-Jester v1** 用于两阶段训练、验证和测试。项目沿用官方划分，将原始 27 个类别合并为上挥、下挥、放大、缩小、无手势和其他六类。下表为实际实验使用的片段数。[官方下载与标注](https://www.qualcomm.com/developer/software/jester-dataset/downloads)

| 实验数据 | 训练 | 验证 | 测试 |
| --- | ---: | ---: | ---: |
| Stage 1 子集 | 8,000 | 1,000 | 1,000 |
| Stage 2 扩展集 | 68,035 | 14,785 | 14,727 |

**IPN-Hand** 用于跨数据集评估。将 Jester 训练好的权重直接用于从连续视频中切出的片段，统一为上挥、下挥、放大、缩小和非目标动作五类。共使用 5,560 段有效片段，其中 3,974 段来自 IPN-Hand 的官方训练划分，1,586 段来自官方测试划分。两部分均只用于评估。[数据集与标注](https://gibranbenitez.github.io/IPN_Hand/)

本地将 Jester 原始帧和官方标注分别放在 `data/20bn-jester-v1/`、`data/jester_labels/`，将 IPN-Hand 视频放在 `data/ipn-hand/`。Stage 1 子集可使用 [build_subset.py](scripts/build_subset.py) 构建。

## 运行演示

在保存了实验记录的本机，从仓库根目录执行。展示读取 `data/` 中的数据清单和 `artifacts/results/` 中的训练、评估记录。已有 `gesture-control` 环境时可跳过第一行。

```bash
conda env create -f environment.yml
conda activate gesture-control
python -m pip install -r streamlit_demo/requirements.txt
python -m streamlit run streamlit_demo/app.py
```

打开 [本地展示页](http://127.0.0.1:8501)，可以查看模型结构、实验结果和推理性能。在接有摄像头的 Windows 电脑上打开「手势控制」开关，上挥使页面向下滚动，下挥使页面向上滚动。

## 方法与结果

每个片段均匀采样 16 帧，再由冻结的 MobileNetV3-Small 逐帧提取特征。GestureMLP 展平帧特征并分类，GestureFormer 用可学习位置嵌入和自注意力建模帧间关系。两者先在 Jester 子集上训练，再在扩大后的训练集上继续训练。

下表使用 Stage 2 权重，在同一批 14,727 段 Jester 测试片段上以 CUDA BF16 AMP 评估。模型名后的数字是注意力 Dropout。

| 模型 | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| GestureMLP | 76.49% | 71.30% |
| GestureFormer 0.0 | **84.17%** | **80.77%** |
| GestureFormer 0.05 | 83.67% | 80.37% |

- **时序消融**比较同一批 Jester 片段的三种帧顺序。Stage 2 GestureFormer 0.0 的 Macro-F1 在原始、随机打乱（10 次平均）和逆序输入下分别为 80.77%、62.24% 和 40.01%。[完整消融数据](artifacts/results/evaluation/temporal_ablation.csv)

  ![Jester 时序消融对比图](artifacts/results/evaluation/figures/temporal-ablation.png)

- **跨数据集评估**将 Stage 2 GestureFormer 0.0 直接用于 IPN-Hand 的 5,560 段有效片段，五分类 Accuracy 为 54.48%，Macro-F1 为 34.51%。[完整分类指标](artifacts/results/evaluation/metrics.csv)

  ![IPN-Hand 跨数据集评估对比图](artifacts/results/evaluation/figures/ipn-hand.png)

- **推理性能**使用演示所用的 Stage 2 GestureFormer 0.0，记为 `Gestrueformer`。完整模型的单片段 FP32 平均前向延迟为 GPU 9.437 ms、CPU 32.843 ms（4 线程）。[完整 CPU/GPU 测速数据](artifacts/results/evaluation/benchmark.csv)

  ![CPU 和 GPU 的 FP32 推理延迟与吞吐量对比图](artifacts/results/evaluation/figures/inference-performance.png)

## 权重与实验复现

仓库提供两个训练阶段各三份按验证集 Macro-F1 选取的 `best.pth`。演示默认使用 [Stage 2 GestureFormer 0.0](artifacts/results/stage2_full_jester_15ep/gesture_former_0_0/best.pth)。

- [Stage 1](artifacts/results) · `gesture_mlp`、`gesture_former_0_0`、`gesture_former_0_05`
- [Stage 2](artifacts/results/stage2_full_jester_15ep) · 同三种模型，继续训练 15 轮

使用已发布权重重跑评估时，请在本地准备 `data/jester_subset/`、`data/jester_stage2/`、`data/ipn-hand/` 和 IPN-Hand 的片段索引 `artifacts/results/ipn_hand/index/manifest.csv`。评估参数见 [evaluate.yaml](configs/evaluate.yaml)。

```bash
python scripts/evaluate.py --output artifacts/results/evaluation_rerun
```

重新训练可从 [Stage 1 入口](scripts/train.py)和 [Stage 2 入口](scripts/train_stage2.py)开始，配置位于 [configs/](configs/)。复跑时为训练指定新的输出目录，以保留随仓库发布的权重。
