import plotly.graph_objects as go
import streamlit as st

from data import BASELINE, DEFAULT, INFERENCE_MODELS, PRECISIONS, complexity, curves, metrics as scores, timings
from ui import COLORS, bars, card, chart, metrics


MIB = 2 ** 20
GPU_FIELDS = {
    "Average Latency": ("latency", "mean_ms", "ms"),
    "P95 Latency": ("latency", "p95_ms", "ms"),
    "Throughput": ("throughput", "videos_per_second", "samples/s"),
    "Peak GPU Memory": ("latency", "memory", "MiB"),
}
STAGE, DATASET = 2, "jester_stage2_test"


def model_size(sizes, classification):
    st.header("模型规模与计算复杂度")
    order = list(INFERENCE_MODELS)
    labels = list(INFERENCE_MODELS.values())
    colors = [COLORS[name] for name in order]
    left, right = st.columns(2)
    with left:
        total, trainable = sizes.loc[order, "parameters"], sizes.loc[order, "trainable_parameters"]
        fig = go.Figure()
        for name, values, pattern in [("冻结参数", total - trainable, "/"), ("可训练参数", trainable, "")]:
            fig.add_bar(
                x=values / 1e6, y=labels, orientation="h", name=name,
                marker=dict(color=colors, pattern=dict(shape=pattern, solidity=.25, bgcolor="#EFF5FC")),
                customdata=values.to_numpy(), text=[f"{v / 1e6:.3f} M" for v in total] if not pattern else None,
                textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>%{customdata:,d} 个参数<extra>%{fullData.name}</extra>",
            )
        fig.update_layout(barmode="stack")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, total.max() / 1e6 * 1.2])
        chart(fig, "Parameter Composition", x="Parameters (M)",
              help="参数量包含冻结特征提取器及分类头。")
    with right:
        values = sizes.loc[order, "flops"] / 1e9
        fig = go.Figure(go.Bar(
            x=values, y=labels, orientation="h", marker_color=colors,
            text=[f"{value:.3f} G" for value in values], textposition="outside", cliponaxis=False,
            hovertemplate="%{y} · %{x:.4f} GFLOPs<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, values.max() * 1.19])
        differences = "\n\n".join(
            f"{INFERENCE_MODELS[model]} 相对 GestureMLP 的 FLOPs 变化为 {(values[model] / values[BASELINE] - 1):+.2%}，"
            f"Macro-F1 变化为 {(classification.loc[model, 'macro_f1'] - classification.loc[BASELINE, 'macro_f1']) * 100:+.2f} pp。"
            for model in order if model != BASELINE
        )
        chart(fig, "Computational Complexity", x="FLOPs (G)",
              help=f"按计数器覆盖的完整模型算子统计，1 MAC 计 2 FLOPs。\n\n{differences}")


@st.fragment
def gpu_charts(gpu):
    st.header("GPU 推理性能",
              help=f"{gpu.hardware.iloc[0]}（8 GB）。Stage {STAGE} 完整模型前向，"
                   f"{int(gpu.warmup.iloc[0])} 次预热，{int(gpu.repeats.iloc[0])} 次重复。"
                   "显存统计使用 CUDA peak allocated。")
    left, right = st.columns(2)
    batches = sorted(gpu.batch_size.unique())
    precision = [key for key in PRECISIONS if key in set(gpu.precision)]
    selected = left.multiselect("推理精度", precision, default=precision, format_func=PRECISIONS.get)
    batch = right.selectbox("批大小", [None, *batches],
                            format_func=lambda value: "按指标使用记录批量" if value is None else f"Batch {value}")
    for pair in (list(GPU_FIELDS)[:2], list(GPU_FIELDS)[2:]):
        for col, title in zip(st.columns(2), pair):
            measurement, field, unit = GPU_FIELDS[title]
            rows = gpu[gpu.precision.isin(selected)]
            if batch is not None:
                rows = rows[rows.batch_size == batch]
            if title == "Peak GPU Memory" and batch is not None:
                measurement = gpu.loc[gpu.batch_size == batch, "measurement"].iloc[0]
            rows = rows[rows.measurement == measurement]
            with col:
                if rows.empty:
                    with card(f"gpu-{title}"):
                        st.markdown(f"### {title}")
                        st.write("所选精度或批大小没有这项记录。")
                    continue
                plotted = rows.assign(Precision=rows.precision.map(PRECISIONS),
                                      memory=rows.peak_allocated_bytes / MIB)
                fig = bars(plotted, "Precision", field, number=".2f", models=INFERENCE_MODELS)
                fig.update_xaxes(categoryorder="array", categoryarray=list(PRECISIONS.values()))
                chart(fig, f"{title} · Batch {int(rows.batch_size.iloc[0])}",
                      y=unit, height=245, key=f"gpu-{title}")


def cpu_charts(cpu):
    timing = cpu[cpu.measurement == "latency"]
    throughput = cpu[cpu.measurement == "throughput"]
    st.header("CPU 推理性能",
              help=f"{timing.hardware.iloc[0]}，{PRECISIONS[timing.precision.iloc[0]]}，"
                   f"Batch {int(timing.batch_size.iloc[0])}，{int(timing.cpu_threads.iloc[0])} 线程，完整模型。")
    latency = timing.melt(id_vars="model", value_vars=["mean_ms", "p95_ms"],
                          var_name="statistic", value_name="ms")
    latency.statistic = latency.statistic.map({"mean_ms": "Average", "p95_ms": "P95"})
    rss = cpu.groupby("model", as_index=False).cpu_peak_rss_bytes.max()
    batch = f"Batch {int(timing.batch_size.iloc[0])}"
    left, middle, right = st.columns(3)
    with left:
        chart(bars(latency, "statistic", "ms", number=".2f", models=INFERENCE_MODELS),
              "Average & P95 Latency", y="ms", height=245)
    with middle:
        chart(bars(throughput.assign(batch=batch), "batch", "videos_per_second",
                   number=".2f", models=INFERENCE_MODELS),
              "Throughput", y="samples/s", height=245)
    with right:
        chart(bars(rss.assign(batch=batch, memory=rss.cpu_peak_rss_bytes / MIB),
                   "batch", "memory", number=".2f", models=INFERENCE_MODELS),
              "Process Peak RSS", y="MiB", height=245,
              help="取同一模型延迟和吞吐记录中的较高值，包含进程和运行库开销。")


@st.fragment
def tradeoff(gpu, sizes, classification):
    st.header("分类性能与计算效率权衡")
    precision = classification.precision.iloc[0]
    rows = gpu[gpu.precision == precision]
    latency = rows[rows.measurement == "latency"].set_index("model")
    throughput = rows[rows.measurement == "throughput"].set_index("model")
    efficiency = {
        "Average Latency (ms)": latency.mean_ms,
        "P95 Latency (ms)": latency.p95_ms,
        "Throughput (samples/s)": throughput.videos_per_second,
        "Peak GPU Memory (MiB)": latency.peak_allocated_bytes / MIB,
        "FLOPs (G)": sizes.flops / 1e9,
        "Total Parameters (M)": sizes.parameters / 1e6,
    }
    performance = {
        "Macro-F1": "macro_f1", "Accuracy": "accuracy", "Macro Precision": "macro_precision",
        "Macro Recall": "macro_recall", "Macro ROC-AUC": "macro_roc_auc_ovr", "Macro AP": "macro_ap",
    }
    left, right = st.columns(2)
    x = left.selectbox("效率指标", list(efficiency))
    y = right.selectbox("分类指标", list(performance))
    if y == "Macro AP":
        result = curves(STAGE, DATASET, precision)
        vertical = {model: result[model]["Macro-average"]["ap"] for model in INFERENCE_MODELS}
    else:
        vertical = classification[performance[y]]
    batch = throughput.batch_size.iloc[0] if x.startswith("Throughput") else latency.batch_size.iloc[0]
    condition = f"测速使用 Batch {int(batch)}。" if x in list(efficiency)[:4] else ""
    fig = go.Figure()
    for model, name in INFERENCE_MODELS.items():
        params = sizes.loc[model, "parameters"]
        fig.add_scatter(
            x=[efficiency[x][model]], y=[vertical[model]], mode="markers", name=name,
            marker=dict(color=COLORS[model], size=[params], sizemode="area",
                        sizeref=2 * sizes.parameters.max() / 36 ** 2, opacity=.83,
                        line=dict(color="white", width=1.5)),
            customdata=[params / 1e6],
            hovertemplate="%{x:.4g} · %{y:.3%}<br>参数量 %{customdata:.3f} M<extra>%{fullData.name}</extra>",
        )
    fig.update_yaxes(tickformat=".1%", rangemode="normal")
    chart(fig, "Performance–Efficiency Trade-off", x=x, y=y, height=360,
          help=f"Stage {STAGE} 检查点，Jester 全量测试集，CUDA {PRECISIONS[precision]}。"
               f"{condition}气泡面积表示总参数量。")


def render_efficiency():
    sizes = complexity()
    gpu, cpu = timings(STAGE, "cuda"), timings(STAGE, "cpu")
    classification = scores(STAGE, DATASET)
    size = sizes.loc[DEFAULT]
    gpu_latency = gpu.query("model == @DEFAULT and precision == 'fp32' and measurement == 'latency'").iloc[0]
    cpu_latency = cpu.query("model == @DEFAULT and measurement == 'latency'").iloc[0]
    model = f"{INFERENCE_MODELS[DEFAULT]}（Stage {STAGE}）"
    metrics([
        ("Total Parameters", f"{size.parameters / 1e6:.3f} M", f"{model} 的完整模型参数量。"),
        ("FLOPs", f"{size.flops / 1e9:.3f} G", f"{model} 单段完整模型前向的运算量。"),
        ("GPU Latency", f"{gpu_latency.mean_ms:.3f} ms",
         f"{model} 的完整模型前向均值。{gpu_latency.hardware}，FP32，Batch {int(gpu_latency.batch_size)}。"),
        ("CPU Latency", f"{cpu_latency.mean_ms:.2f} ms",
         f"{model} 的完整模型前向均值。{cpu_latency.hardware}，FP32，Batch {int(cpu_latency.batch_size)}，"
         f"{int(cpu_latency.cpu_threads)} 线程。"),
    ])
    model_size(sizes, classification)
    gpu_charts(gpu)
    cpu_charts(cpu)
    tradeoff(gpu, sizes, classification)
