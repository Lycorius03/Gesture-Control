import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import (
    BASELINE, CLASSES, CLASS_LABELS, EVALUATION, IPN_CLASSES, MODELS, PRECISIONS, TESTS,
    class_scores, confusion, csv, curves, evaluation, metrics as scores, run_dir,
)
from efficiency import render_efficiency
from ui import COLORS, DASHES, bars, card, chart, metrics


CORE = {
    "Accuracy": "accuracy", "Macro Precision": "macro_precision", "Macro Recall": "macro_recall",
    "Macro-F1": "macro_f1", "Macro Specificity": "specificity",
    "Macro ROC-AUC": "macro_roc_auc_ovr", "Macro AP": "macro_ap",
}
MACRO = "Macro-average"


def overall(summary):
    st.header("总体分类性能")
    fields = {value: label for label, value in CORE.items() if value in summary}
    all_scores = summary[list(fields)].rename(columns=fields)
    grouped = all_scores.iloc[:, :5].reset_index().melt(id_vars="model", var_name="metric", value_name="score")
    left, right = st.columns(2)
    with left:
        chart(bars(grouped, "metric", "score", number=".2%"), "Overall Classification Performance",
              y="Score", percent=True)
    with right, card("classification"):
        st.markdown("### Classification Metrics", help="Specificity 为逐类真负率的宏平均，蓝色标记各行最高值。")
        table = all_scores.rename(index=MODELS).T
        st.dataframe(table.style.format("{:.4f}").highlight_max(axis=1, color="#DBEAFE"),
                     width="stretch")


@st.fragment
def history_and_transfer(stage, dataset):
    st.header("训练历史与阶段变化")
    left, right = st.columns(2)
    with left:
        stage_col, metric_col = st.columns(2)
        history_stage = stage_col.selectbox("训练阶段", (1, 2), index=stage - 1,
                                           format_func=lambda n: f"Stage {n}")
        fields = {
            "Loss · Train / Validation": ("train_loss", "validation_loss"),
            "Validation Accuracy": ("accuracy",),
            "Validation Macro-F1": ("macro_f1",),
        }
        metric = metric_col.selectbox("训练指标", list(fields))
        fig = go.Figure()
        for model, name in MODELS.items():
            run = csv(run_dir(history_stage, model) / "history.csv")
            for field in fields[metric]:
                split = "Train" if field == "train_loss" else "Validation"
                fig.add_scatter(x=run.epoch, y=run[field], mode="lines", legendgroup=model,
                                name=name, showlegend=field != "validation_loss",
                                line=dict(color=COLORS[model], dash="dash" if field == "validation_loss" else "solid"),
                                hovertemplate=f"Epoch %{{x}} · %{{y:.4f}}<extra>{name} / {split}</extra>")
        loss = metric == "Loss · Train / Validation"
        chart(fig, "Training History", x="Epoch", y="Loss" if loss else "Score",
              help="实线为训练损失，虚线为验证损失。点击图例可切换该模型的两条曲线。" if loss else None)
    with right:
        difference_metric = st.selectbox("阶段对比指标", ["Macro-F1", "Accuracy"], key="transfer_metric")
        field = CORE[difference_metric]
        previous, current = scores(1, dataset)[field], scores(2, dataset)[field]
        fig = go.Figure()
        for model, name in MODELS.items():
            start, end = previous[model], current[model]
            fig.add_scatter(
                x=[start, end], y=[name, name], mode="lines+markers+text", name=name, showlegend=False,
                line=dict(color=COLORS[model], width=2), marker=dict(color=COLORS[model], size=11,
                                                                   symbol=["circle-open", "circle"]),
                text=["", f"{100 * (end - start):+.2f} pp"], textposition="top center",
                customdata=["Stage 1", "Stage 2"],
                hovertemplate="%{customdata} · %{x:.2%}<extra>%{y}</extra>",
            )
        fig.update_xaxes(tickformat=".0%", range=[max(0, min(previous.min(), current.min()) - .045),
                                                  min(1, max(previous.max(), current.max()) + .045)])
        fig.update_yaxes(autorange="reversed")
        chart(fig, "Stage-wise Performance", x=difference_metric,
              help=f"空心点为 Stage 1，实心点为 Stage 2。两组权重均在同一批 {TESTS[dataset]}样本上比较。")


def curve_plot(profiles, label, kind, low_fpr=False):
    roc = kind == "roc"
    fig = go.Figure()
    if roc:
        fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, layer="below",
                      line=dict(dash="dot", color="#94A3B8"))
        fig.update_xaxes(range=[0, .1 if low_fpr else 1], tickformat=".0%")
    else:
        fig.update_xaxes(range=[0, 1], tickformat=".0%")
    for model, name in MODELS.items():
        part = profiles[model][label]
        x, y = part[kind]
        number = part["auc" if roc else "ap"]
        score_name = "AUC" if roc else "AP"
        fig.add_scatter(x=x, y=y, mode="lines", name=f"{name} · {score_name} {number:.4f}",
                        line=dict(color=COLORS[model], dash=DASHES[model], width=2,
                                  shape="linear" if roc else "vh"),
                        hovertemplate="%{x:.2%} · %{y:.2%}<extra>%{fullData.name}</extra>")
    return fig


@st.fragment
def curve_pair(profiles, *, prefix, classes, show_zoom=True):
    left, right = st.columns(2)
    label = left.selectbox("平均方式或类别", [MACRO, *classes], key=f"{prefix}_curve_label",
                           format_func=lambda name: CLASS_LABELS.get(name, name))
    zoom = show_zoom and right.toggle("ROC 局部 · FPR ≤ 10%", key=f"{prefix}_low_fpr")
    with left:
        chart(curve_plot(profiles, label, "roc", zoom), "ROC Curve", x="False Positive Rate",
              y="True Positive Rate", percent=True, key=f"{prefix}_roc",
              help="使用逐片段概率计算 OvR 曲线，宏平均时各类别等权。")
    with right:
        chart(curve_plot(profiles, label, "pr"), "Precision–Recall Curve", x="Recall",
              y="Precision", percent=True, key=f"{prefix}_pr",
              help="宏平均在各类别的实际 Recall 阶梯上等权计算。")


@st.fragment
def error_analysis(matrices, per_class, model):
    st.header("类别级性能与错误分析")
    measure = st.selectbox("类别指标", ["Precision", "Recall", "F1-score", "Specificity"], index=2)
    chart(bars(per_class, "类别", measure, number=".2%"), "Per-Class Classification Performance",
          y=measure, percent=True)
    model_col, scale_col = st.columns(2)
    selected = model_col.selectbox("分析模型", list(MODELS), index=list(MODELS).index(model),
                                   format_func=MODELS.get)
    normalized = scale_col.selectbox("矩阵显示", (True, False),
                                     format_func={True: "按真实类别归一化", False: "原始计数"}.get)
    matrix = matrices[selected]
    left, right = st.columns(2)
    with left:
        labels = ["上挥", "下挥", *[CLASS_LABELS[label] for label in matrix.index[2:]]]
        z = matrix.div(matrix.sum(axis=1), axis=0).to_numpy() if normalized else matrix.to_numpy()
        fmt = ".1%" if normalized else ",d"
        fig = go.Figure(go.Heatmap(
            x=labels, y=labels, z=z, zmin=0, zmax=1 if normalized else None,
            colorscale=[[0, "#EFF6FF"], [.5, "#60A5FA"], [1, "#1D4ED8"]],
            texttemplate="%{z:" + fmt + "}", colorbar=dict(tickformat=".0%" if normalized else ",d", thickness=14),
            hovertemplate="真实 %{y}<br>预测 %{x}<br>%{z:" + fmt + "}<extra></extra>",
        ))
        fig.update_xaxes(tickangle=0)
        fig.update_yaxes(autorange="reversed")
        chart(fig, "Confusion Matrix", x="预测类别", y="真实类别", height=355)
    with right:
        counts = matrix.to_numpy()
        action, negative = slice(0, 4), slice(4, None)
        incorrect = counts.sum() - np.trace(counts)
        wrong_action = counts[action, action].sum() - np.trace(counts[action, action])
        values = [counts[negative, action].sum(), counts[action, negative].sum(), wrong_action]
        values.append(incorrect - sum(values))
        labels = ["非目标误触发", "目标漏识别", "目标类别混淆", "非目标类别互判"]
        shares = [value / incorrect if incorrect else 0 for value in values]
        fig = go.Figure(go.Bar(
            x=shares, y=labels, orientation="h", customdata=values, marker_color="#2563EB",
            text=[f"{share:.1%}" for share in shares], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}<br>%{customdata:,} 段 · %{x:.1%}<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickformat=".0%", range=[0, max(shares) * 1.25 or 1])
        chart(fig, f"错误构成（{incorrect:,} 段）", x="占全部错误的比例", height=305,
              help="非目标包含无手势和其他两类。非目标误触发指非目标片段被判为目标手势。")


@st.fragment
def temporal_chart(temporal):
    st.header("时序消融实验")
    ordered = temporal.pivot(index="model", columns="condition", values="macro_f1")["ordered"]
    absolute, relative = "Macro-F1", "相对性能保留率"
    mode = st.segmented_control("时序指标", [absolute, relative], default=absolute)
    labels = {"ordered": "原始时序", "shuffle_mean": "随机打乱", "reverse": "逆序"}
    plot = temporal.assign(输入=temporal.condition.map(labels))
    plot["score"] = plot.macro_f1 if mode != relative else plot.macro_f1 / plot.model.map(ordered)
    fig = bars(plot, "输入", "score", number=".2%")
    fig.update_xaxes(categoryorder="array", categoryarray=list(labels.values()))
    repeats = int(temporal.repeats.max())
    chart(fig, "Temporal Ablation", y=mode or absolute, percent=True,
          help=f"打乱结果为 {repeats} 次试验的均值。保留率为该条件的 Macro-F1 除以原始时序 Macro-F1。")


def cross_dataset(stage, precision, cross):
    st.header("跨数据集泛化评估")
    summary = scores(stage, "ipn_hand")
    st.write(f"用 Jester 训练的模型直接识别 IPN-Hand 的 {summary.samples.iloc[0]:,} 个有效片段。")
    fields = {"macro_roc_auc_ovr": "Macro ROC-AUC"}
    if cross is not None:
        summary = summary.assign(macro_ap={name: cross[name][MACRO]["ap"] for name in MODELS})
        fields["macro_ap"] = "Macro AP"
    frame = summary[list(fields)].rename(columns=fields).reset_index().melt(
        id_vars="model", var_name="指标", value_name="score")
    chart(bars(frame, "指标", "score", number=".4f"), "Jester → IPN-Hand", y="Score", percent=True,
          help=f"Stage {stage} 检查点，CUDA {PRECISIONS[precision]}。合用 IPN 官方 Train 与 Test 的有效片段。"
               "按物理方向对齐四类目标手势，合并无手势与其他类的 Softmax 概率后进行五类 OvR 评估。")
    if cross is not None:
        curve_pair(cross, prefix="ipn", classes=IPN_CLASSES, show_zoom=False)


def radar(summary, temporal, cross):
    st.header("综合能力评价")
    shuffled = temporal[temporal.condition == "shuffle_mean"].set_index("model").macro_f1
    axes = ["Accuracy", "Macro-F1", "ROC-AUC", "Macro AP", "Target Gesture Recall",
            "Shuffle F1", "Cross-dataset AUC", "Cross-dataset AP"]
    fig = go.Figure()
    for model, name in MODELS.items():
        row, outside = summary.loc[model], cross[model][MACRO]
        values = [row.accuracy, row.macro_f1, row.macro_roc_auc_ovr, row.macro_ap,
                  row.command_macro_recall, shuffled[model], outside["auc"], outside["ap"]]
        color = COLORS[model]
        rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
        fig.add_scatterpolar(
            r=values + values[:1], theta=axes + axes[:1], name=name, fill="toself",
            line=dict(color=color, dash=DASHES[model]), fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.09)",
            hovertemplate="%{theta} · %{r:.4f}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], dtick=.2), bgcolor="#FFFFFF"))
    chart(fig, "Model Capability Profile", height=420,
          help="各轴使用原始 0–1 值。Cross-dataset 两轴来自 IPN-Hand 五类任务，其余来自当前所选 Jester 六类任务。")


def render_results():
    one, two, three = st.columns(3)
    stage = one.selectbox("检查点阶段", (1, 2), index=1, format_func=lambda n: f"Stage {n}")
    dataset = two.selectbox("测试集", list(TESTS), index=1, format_func=TESTS.get)
    model = three.selectbox("指标卡模型", list(MODELS), index=1, format_func=MODELS.get)
    summary = scores(stage, dataset).copy()
    precision = summary.precision.iloc[0]
    has_predictions = (EVALUATION / "predictions.csv").is_file()
    profiles = curves(stage, dataset, precision) if has_predictions else None
    matrices = {name: confusion(stage, dataset, name, precision) for name in MODELS}
    per_class = pd.concat([class_scores(matrix).assign(model=name) for name, matrix in matrices.items()])
    per_class["类别"] = per_class.index.map(CLASS_LABELS)
    summary["specificity"] = per_class.groupby("model")["Specificity"].mean()
    if profiles is not None:
        summary["macro_ap"] = {name: profiles[name][MACRO]["ap"] for name in MODELS}
    row = summary.loc[model]
    delta = (row.macro_f1 - summary.loc[BASELINE, "macro_f1"]) * 100
    context = f"{TESTS[dataset]}共 {int(row.samples):,} 段，使用 CUDA {PRECISIONS[precision]} 评估。"
    metrics([
        ("Accuracy", f"{row.accuracy:.2%}", context),
        ("Macro-F1", f"{row.macro_f1:.2%}", "六类 F1 非加权平均"),
        ("Macro ROC-AUC", f"{row.macro_roc_auc_ovr:.4f}", "六类 One-vs-Rest AUC 宏平均"),
        ("F1 Improvement", f"{delta:+.2f} pp", "同一阶段、测试集和精度下相对 GestureMLP 的百分点差"),
    ])
    overall(summary)
    history_and_transfer(stage, dataset)
    if profiles is not None:
        st.header("ROC 与 P-R 曲线")
        curve_pair(profiles, prefix="jester", classes=CLASSES)
    error_analysis(matrices, per_class, model)
    temporal = evaluation("temporal_ablation").query(
        "checkpoint_stage == @stage and dataset == @dataset and precision == @precision "
        "and condition != 'shuffle'"
    )
    temporal_chart(temporal)
    cross = curves(stage, "ipn_hand", precision) if has_predictions else None
    cross_dataset(stage, precision, cross)
    if cross is not None:
        radar(summary, temporal, cross)


st.title("实验结果")
classification_tab, efficiency_tab = st.tabs(["分类实验", "推理性能"], key="result_section", on_change="rerun")
if classification_tab.open:
    with classification_tab:
        render_results()
if efficiency_tab.open:
    with efficiency_tab:
        render_efficiency()
