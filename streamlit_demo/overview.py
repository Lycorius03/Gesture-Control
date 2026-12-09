from pathlib import Path

import streamlit as st

from data import DEFAULT, INFERENCE_MODELS, MODELS, PRECISIONS, complexity, metrics as scores, timings
from ui import metrics


st.html("""<section class="hero">
  <div class="hero-intro">
    <h1>动态手势识别</h1>
    <p>从一段短视频识别手部动作。系统区分向上挥动、向下挥动、放大、缩小、无手势和其他动作。</p>
    <p>我们在 Jester 上训练和比较两种轻量模型，在 IPN-Hand 上检验跨数据集泛化。实验还分析帧顺序对识别的影响，并测量 CPU 和 GPU 上的推理开销。</p>
  </div>
  <ol class="overview-pipeline" aria-label="识别流程">
    <li><strong>视频采样</strong><span>均匀选取 16 帧，保留动作的时间顺序</span></li>
    <li><strong>逐帧提取特征</strong><span>冻结的 MobileNetV3-Small 编码每帧图像</span></li>
    <li><strong>片段分类</strong><span>GestureMLP 展平特征序列，GestureFormer 用注意力建模时序</span></li>
  </ol>
</section>""")

summary = scores(2, "jester_stage2_test").loc[DEFAULT]
size = complexity().loc[DEFAULT]
gpu = timings(2, "cuda").query("model == @DEFAULT and precision == 'fp32' and measurement == 'latency'").iloc[0]
model = f"{MODELS[DEFAULT]}（Stage 2）"
inference_model = f"{INFERENCE_MODELS[DEFAULT]}（Stage 2）"
test = f"{model} 在 Jester 全量测试集上的结果，共 {int(summary.samples):,} 段。评估使用 CUDA {PRECISIONS[summary.precision]}。"
st.header("模型表现")
metrics([
    ("Test Accuracy", f"{summary.accuracy:.2%}", test),
    ("Macro ROC-AUC", f"{summary.macro_roc_auc_ovr:.4f}", test),
    ("Total Parameters", f"{size.parameters / 1e6:.3f} M", f"{inference_model} 的完整模型参数量，含冻结特征提取器。"),
    ("GPU Inference Latency", f"{gpu.mean_ms:.3f} ms",
     f"{inference_model} 的完整模型前向均值。{gpu.hardware}，FP32，Batch {int(gpu.batch_size)}。"),
])

st.header("操作演示")
st.video(Path(__file__).resolve().parents[1] / "artifacts" / "Gesture-control演示.mp4")
