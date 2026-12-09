import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from data import CLASSES, CLASS_LABELS, DATASETS, MODELS, RESULTS, csv, run_dir
from ui import BLUE, card, chart


SPLITS = {"train": "Train", "validation": "Validation", "test": "Test"}


def insert_figure(filename, description):
    st.html(f'<div class="figure-scroll" tabindex="0"><img src="./app/static/{filename}" alt="{description}"></div>')


def datasets():
    st.header("数据集与任务定义")
    has_jester_labels = all((path / "labels" / f"{split}.csv").is_file()
                            for path in DATASETS.values() for split in SPLITS)
    ipn_manifest = RESULTS / "ipn_hand/index/manifest.csv"
    one, two = st.columns(2)
    with one, card("jester"):
        st.subheader("20BN-Jester")
        st.write("按官方分区训练和测试。Stage 1 使用子集，Stage 2 扩大训练集。")
        if has_jester_labels:
            counts = {stage: {split: len(csv(path / "labels" / f"{split}.csv")) for split in SPLITS}
                      for stage, path in DATASETS.items()}
            table = pd.DataFrame(counts).rename(index=SPLITS, columns={1: "Stage 1", 2: "Stage 2"}).T
            table["总计"] = table.sum(axis=1)
            st.table(table.style.format("{:,}"))
    with two, card("ipn"):
        st.subheader("IPN-Hand")
        st.write("用于零样本评估，包含四种目标手势和一个合并后的非目标类别。")
        if ipn_manifest.is_file():
            ipn = csv(ipn_manifest)
            counts_ipn = ipn.official_split.value_counts()
            st.metric("有效评估片段", f"{len(ipn):,}",
                      help=f"IPN-Hand 官方 Train {counts_ipn.get('train', 0):,} 段，"
                           f"Test {counts_ipn.get('test', 0):,} 段。两部分均用于外部评估。")
    with card("mapping"):
        st.subheader("Jester 类别映射")
        st.write("Jester 的 27 个原始类别归并为项目的 6 类。")
        insert_figure("jester-class-mapping.png",
                      "手向上挥动对应 Swiping Up、Sliding Two Fingers Up。"
                      "手向下挥动对应 Swiping Down、Sliding Two Fingers Down。"
                      "放大对应 Pulling Two Fingers In、Zooming In With Full Hand、Zooming In With Two Fingers。"
                      "缩小对应 Pushing Two Fingers Away、Zooming Out With Full Hand、Zooming Out With Two Fingers。"
                      "无手势对应 No gesture。其他对应 Swiping Left、Swiping Right、Pushing Hand Away、Pulling Hand In、"
                      "Sliding Two Fingers Left、Sliding Two Fingers Right、Rolling Hand Forward、Rolling Hand Backward、"
                      "Turning Hand Clockwise、Turning Hand Counterclockwise、Thumb Up、Thumb Down、Shaking Hand、"
                      "Stop Sign、Drumming Fingers、Doing other things。")
    if has_jester_labels:
        distribution()


@st.fragment
def distribution():
    left, right = st.columns(2)
    stage = left.selectbox("类别分布的数据阶段", list(DATASETS), index=1, format_func=lambda n: f"Stage {n}")
    split = right.selectbox("数据分区", list(SPLITS), format_func=SPLITS.get)
    labels = csv(DATASETS[stage] / "labels" / f"{split}.csv")
    counts = labels.class_name.value_counts().reindex(CLASSES, fill_value=0)
    fig = go.Figure(go.Bar(x=counts, y=[CLASS_LABELS[label] for label in CLASSES], orientation="h",
                           marker_color=BLUE, hovertemplate="%{y} · %{x:,} 段<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    chart(fig, f"类别分布（{len(labels):,} 段）", x="片段数", height=248)


def sample_sequence():
    root = DATASETS[2]
    labels = csv(root / "labels/test.csv")
    sample = labels[labels.original_label == "Zooming In With Full Hand"].iloc[0]
    sampling = csv(root / "sampling.csv")
    row = sampling[(sampling.split == "test") & (sampling.video_id == sample.video_id)].iloc[0]
    indices = [int(frame.removesuffix(".jpg")) for frame in row.frames.split()]
    return indices, int(sample.video_id), sample.original_label, int(row.original_frame_count)


def preprocessing():
    st.header("数据预处理")
    with card("sampling"):
        st.markdown("### 均匀采样 16 帧", help="训练时，同一片段的所有帧共享旋转、裁剪、翻转、颜色抖动和灰度转换的随机设置。")
        root = DATASETS[2]
        if (root / "labels/test.csv").is_file() and (root / "sampling.csv").is_file():
            indices, video, label, frames = sample_sequence()
            cells = "".join(f"<span>{index:02d}</span>" for index in indices)
            st.write(f"例如，Jester 的 {label} 片段（视频 {video}）从 {frames} 帧中选取以下帧。")
            st.html(f'<div class="frame-strip">{cells}</div>')
        st.write("采样保留首尾帧。每帧经过缩放、中心裁剪和 ImageNet 归一化后送入模型。")


def architectures():
    st.header("模型架构")
    st.write("两种模型共用冻结的 MobileNetV3-Small 逐帧提取特征。")
    with card("mlp"):
        st.subheader("GestureMLP")
        st.write("把逐帧特征投影并展平为一个向量，再通过全连接层完成六分类。")
        insert_figure("gesture-mlp.png",
                      "冻结骨干为 16 帧各生成 576 维特征。共享投影把每帧映射到 128 维，Flatten 将其展平为 2048 维。"
                      "分类头通过两层线性变换输出六类分数。")
    with card("former"):
        st.subheader("GestureFormer")
        st.write("为 16 个帧位置分别学习位置向量，与对应的帧嵌入相加后送入两层 Transformer。"
                 "注意力池化汇聚各帧特征，再完成六分类。")
        insert_figure("gesture-former.png",
                      "局部放大展示 16×128 的帧嵌入与 16×128 的可学习位置嵌入逐行相加，得到同尺寸的编码器输入。"
                      "主图将两层 Transformer 编码器画为一个模块，后接注意力池化和线性分类层。")


def training():
    st.header("两阶段训练策略")
    st.write("先在 Jester 子集上训练分类头，再从各自的最佳权重出发，在更大的训练集上以较低学习率继续训练。")
    runs = []
    for stage in DATASETS:
        for model, name in MODELS.items():
            directory = run_dir(stage, model)
            cfg = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
            history = csv(directory / "history.csv")
            runs.append({
                "阶段": f"Stage {stage}", "模型": name, "已记录轮数": len(history), "配置轮数": cfg["epochs"],
                "Batch": cfg["batch_size"], "帧块": cfg["frame_batch_size"],
                "初始 LR": f"{cfg['learning_rate']:.1e}", "Weight Decay": cfg["weight_decay"],
                "梯度裁剪": cfg["max_grad_norm"], "Seed": cfg["seed"], "AMP": cfg["amp"],
            })
    with st.expander("训练配置与权重保存"):
        st.dataframe(runs, hide_index=True, width="stretch")
        st.write("分类头使用 AdamW、CosineAnnealingLR 与 Cross-Entropy。按验证集 Macro-F1 更新 best.pth，每轮保存 last.pth 供续训。"
                 "Stage 2 迁移分类头和冻结特征提取器权重，并初始化新的优化器和调度器。")


st.title("模型与方法")
datasets()
preprocessing()
architectures()
training()
