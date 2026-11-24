from collections import Counter

import cv2
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torchvision.tv_tensors import Video
from tqdm import tqdm

from gesture_control.data.catalog import JesterCatalog
from gesture_control.data.ipn_hand import CLASSES, EXPECTED_SEGMENTS, iter_clips, read_csv
from gesture_control.data.transforms import VideoPreprocessor
from gesture_control.training.experiment import ExperimentLog

from .evaluator import EvaluationConfig, Evaluator
from .metrics import EvaluationMetrics
from .report import EvaluationReport, plt


MODELS = {
    "gesture_mlp": "GestureMLP",
    "gesture_former_0_0": "GestureFormer (0.0)",
    "gesture_former_0_05": "GestureFormer (0.05)",
}
RAW_CLASSES = JesterCatalog.TARGET_CLASSES
COMMAND_OUTPUTS = (
    next(name for name, originals, _ in JesterCatalog.GROUPS if "Swiping Up" in originals),
    next(name for name, originals, _ in JesterCatalog.GROUPS if "Swiping Down" in originals),
    "zoom_in",
    "zoom_out",
)
COMMAND_INDICES = [RAW_CLASSES.index(name) for name in COMMAND_OUTPUTS]
NON_COMMAND_INDICES = [RAW_CLASSES.index(name) for name in ("no_gesture", "other")]


class IPNHandMetrics(EvaluationMetrics):
    CLASSES = CLASSES


def probabilities(logits):
    if logits.ndim != 2 or logits.shape[1] != len(RAW_CLASSES) or not torch.isfinite(logits).all():
        raise ValueError("Expected finite six-class logits")
    raw = logits.float().softmax(dim=1)
    non_command = raw[:, NON_COMMAND_INDICES].sum(dim=1, keepdim=True)
    return raw, torch.cat((raw[:, COMMAND_INDICES], non_command), dim=1)


def batches(root, samples, batch_size):
    preprocess = VideoPreprocessor(training=False)
    videos, records = [], []
    for sample, frames in iter_clips(root, samples):
        # Use the same uint8 RGB [T, C, H, W] input as JesterDataset.
        clip = Video(torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous())
        videos.append(preprocess(clip))
        records.append(sample)
        if len(videos) == batch_size:
            yield torch.stack(videos), records
            videos, records = [], []
    if videos:
        yield torch.stack(videos), records


def check_shared_extractor(evaluators):
    reference = next(iter(evaluators.values()))
    weights = reference.extractor.state_dict()
    settings = (reference.device, reference.amp_enabled, reference.amp_dtype)
    for model, evaluator in evaluators.items():
        other = evaluator.extractor.state_dict()
        if (evaluator.device, evaluator.amp_enabled, evaluator.amp_dtype) != settings:
            raise ValueError(f"Inference settings differ for {model}")
        if weights.keys() != other.keys() or any(
            not torch.equal(value, other[key]) for key, value in weights.items()
        ):
            raise ValueError(f"MobileNetV3-Small weights differ for {model}")
    return reference


@torch.inference_mode()
def predict(root, samples, evaluators, batch_size):
    reference = check_shared_extractor(evaluators)
    predictions = {name: [] for name in evaluators}
    with tqdm(total=len(samples), desc="IPN Hand evaluation", unit="clip", mininterval=5) as progress:
        for videos, records in batches(root, samples, batch_size):
            # Extract once, then give all three heads exactly the same features.
            with reference.autocast():
                features = reference.extractor(videos.to(reference.device))
            for name, evaluator in evaluators.items():
                raw, mapped = probabilities(evaluator.classify(features))
                raw_predictions = raw.argmax(dim=1).tolist()
                mapped_predictions = mapped.argmax(dim=1).tolist()
                outputs = zip(records, raw.tolist(), mapped.tolist(), raw_predictions, mapped_predictions)
                for sample, p6, p5, pred6, pred5 in outputs:
                    predictions[name].append({
                        "model": name,
                        "sample_id": sample["sample_id"],
                        "video_id": sample["video_id"],
                        "official_split": sample["official_split"],
                        "start_frame": sample["start_frame"],
                        "end_frame": sample["end_frame"],
                        "original_label": sample["original_label"],
                        "true_label": sample["mapped_label"],
                        "predicted_label": CLASSES[pred5],
                        "raw_predicted_label": RAW_CLASSES[pred6],
                        **{f"p6_{label}": value for label, value in zip(RAW_CLASSES, p6)},
                        **{f"p5_{label}": value for label, value in zip(CLASSES, p5)},
                    })
            progress.update(len(records))

    expected_ids = Counter(row["sample_id"] for row in samples)
    for name, rows in predictions.items():
        if Counter(row["sample_id"] for row in rows) != expected_ids:
            raise ValueError(f"Incomplete sample coverage for {name}")
    return predictions


def compute_metrics(predictions):
    targets = [CLASSES.index(row["true_label"]) for row in predictions]
    predicted = [CLASSES.index(row["predicted_label"]) for row in predictions]
    result = IPNHandMetrics.compute(targets, predicted)
    supported_recalls = [row["recall"] for row in result["per_class"].values() if row["support"]]
    result["balanced_accuracy"] = float(np.mean(supported_recalls))
    return result


def plot_matrices(metrics, destination):
    for key, title, fmt in (
        ("confusion_matrix", "Counts", "d"),
        ("normalized_confusion_matrix", "Normalized by true class", ".1%"),
    ):
        figure, axes = plt.subplots(1, len(metrics), figsize=(15, 5.2), layout="constrained")
        vmax = 1 if fmt == ".1%" else max(np.max(result[key]) for result in metrics.values())
        for axis, (name, result) in zip(axes, metrics.items()):
            matrix = np.asarray(result[key])
            display = ConfusionMatrixDisplay(matrix, display_labels=CLASSES)
            display.plot(
                ax=axis, cmap="Blues", colorbar=False, values_format=fmt, xticks_rotation=40,
                im_kw={"vmin": 0, "vmax": vmax},
            )
            for value, text in zip(matrix.flat, display.text_.flat):
                text.set_color("white" if value / vmax >= 0.65 else "#112a46")
            axis.set_title(MODELS[name])
        figure.suptitle(f"Jester → IPN Hand | {title}")
        figure.savefig(destination / f"{key}.png", dpi=160)
        plt.close(figure)


def write_results(destination, manifest, predictions, metadata):
    log = ExperimentLog(destination)
    metrics = {name: compute_metrics(rows) for name, rows in predictions.items()}
    summary = []
    class_rows = []
    matrices = []
    for name, result in metrics.items():
        summary.append({
            "model": name,
            "samples": result["samples"],
            "expected_samples": EXPECTED_SEGMENTS,
            "annotated_samples": len(manifest),
            "coverage": result["samples"] / EXPECTED_SEGMENTS,
            **{key: result[key] for key in (
                "accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy",
            )},
            "nftr": result["negative_ftr"],
            "false_triggers": result["false_triggers"],
            "non_command_support": result["negative_samples"],
            **{f"{label}_recall": result["per_class"][label]["recall"] for label in CLASSES[:-1]},
        })
        class_rows.extend(
            {"model": name, "label": label, **scores} for label, scores in result["per_class"].items()
        )
        matrices.extend({
            "model": name,
            "true_label": actual,
            "predicted_label": predicted,
            "count": result["confusion_matrix"][i][j],
            "normalized_by_true_class": result["normalized_confusion_matrix"][i][j],
        } for i, actual in enumerate(CLASSES) for j, predicted in enumerate(CLASSES))

    log.write_csv("predictions.csv", [row for rows in predictions.values() for row in rows])
    log.write_csv("summary.csv", summary)
    log.write_csv("class_metrics.csv", class_rows)
    log.write_csv("confusion_matrices.csv", matrices)
    log.write_json("metadata.json", metadata)
    plot_matrices(metrics, destination)
    write_report(destination, manifest, summary, metrics, metadata)


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def write_report(destination, manifest, summary, metrics, metadata):
    samples = summary[0]["samples"]
    excluded = Counter(row["reason"] for row in manifest if row["status"] != "available")
    supports = next(iter(metrics.values()))["per_class"]
    majority = supports["non_command"]["support"] / samples
    lines = [
        "# Jester → IPN Hand 零样本跨数据集评估", "",
        f"三个 Jester 最佳 checkpoint 均在同一批 {samples:,} 个 IPN Hand 片段上完成评估，"
        f"覆盖官方 {EXPECTED_SEGMENTS:,} 个片段的 {samples / EXPECTED_SEGMENTS:.2%}。"
        "评估汇集 IPN Hand 官方 train 和 test 中可完整读取的片段，权重仅来自 Jester 实验。",
        "", f"本地标注共 {len(manifest):,} 条。各排除原因和数量为 "
        + ("、".join(f"`{reason}` {count} 段" for reason, count in excluded.items()) or "无")
        + "。原始边界和逐条排除记录见 [Manifest](../index/manifest.csv)。",
        "", "## 评估协议", "",
        "从原 AVI 顺序解码，以 1-based 闭区间均匀取 16 帧。短片段在区间内重复取样。"
        "RGB 使用 Jester 测试 Transform，短边等比缩放至 256，中心裁剪至 224×224，"
        "再转换为浮点并使用 ImageNet 均值和标准差归一化。三个 checkpoint 的特征提取器权重相同，"
        "每批共享一份 MobileNetV3-Small 特征。", "",
        f"运行设备为 {metadata['environment']['gpu'] or metadata['environment']['device']}，"
        f"推理精度为 `{metadata['environment']['amp_dtype']}`，"
        f"每批最多 {metadata['batch_size']} 段。分类头在 `eval()` 和 `torch.inference_mode()` 下运行。", "",
        "两个 GestureFormer 的 0.0 与 0.05 沿用现有训练产物目录所标识的 Attention Dropout。"
        "checkpoint 配置未单独序列化该值，推理时 Dropout 关闭。", "",
        "G03、G04、G10、G11 分别映射到 `swipe_up`、`swipe_down`、`zoom_in`、`zoom_out`。"
        "其余原始标签映射到 `non_command`。Jester 训练时的 `scroll_down` 和 `scroll_up` "
        "分别对应手部向上和向下，按此动作方向重命名。对六维 logits 先做 Softmax，"
        "再相加 `no_gesture` 与 `other` 的概率，以五类概率最大值为预测。", "",
        "## 三模型结果", "",
        "| 模型 | 最佳 epoch | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Balanced Accuracy | NFTR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        name = row["model"]
        scores = [percent(row[key]) for key in (
            "accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy", "nftr",
        )]
        lines.append("| " + " | ".join([MODELS[name], str(metadata["models"][name]["epoch"]), *scores]) + " |")

    top_f1 = max(summary, key=lambda row: row["macro_f1"])
    top_accuracy = max(summary, key=lambda row: row["accuracy"])
    lines.extend([
        "", f"`non_command` 占 {majority:.2%}，全判为该类可得到同等比例的 Accuracy。"
        f"三模型中 {MODELS[top_accuracy['model']]} 的 Accuracy 最高，"
        f"{MODELS[top_f1['model']]} 的 Macro-F1 最高。"
        "Balanced Accuracy 对有真实样本的类别取 Recall 均值，"
        "本次五类齐全时与 Macro-Recall 相同。",
        "", "## 四种指令手势", "",
        "| 真值 | Support | " + " | ".join(MODELS[name] for name in metrics) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in metrics) + " |",
    ])
    for label in CLASSES[:-1]:
        cells = [percent(result["per_class"][label]["recall"]) for result in metrics.values()]
        lines.append(f"| `{label}` | {supports[label]['support']} | " + " | ".join(cells) + " |")
    command_recalls = [
        percent(np.mean([result["per_class"][label]["recall"] for label in CLASSES[:-1]]))
        for result in metrics.values()
    ]
    lines.append("| 四类平均 Recall | — | " + " | ".join(command_recalls) + " |")

    lines.append("")
    for i, label in enumerate(CLASSES[:-1]):
        name = max(metrics, key=lambda model: metrics[model]["per_class"][label]["recall"])
        row = metrics[name]["confusion_matrix"][i]
        errors = {
            other_label: count for j, (other_label, count) in enumerate(zip(CLASSES, row)) if j != i
        }
        largest = max(errors.values())
        detail = f"- `{label}` 的最高 Recall 来自 {MODELS[name]}（{row[i]}/{sum(row)}）。"
        if largest:
            destinations = [f"`{other_label}`" for other_label, count in errors.items() if count == largest]
            qualifier = "各 " if len(destinations) > 1 else ""
            detail += f"该模型对此类最常见的误判去向为 {'、'.join(destinations)}（{qualifier}{largest} 段）。"
        lines.append(detail)

    lines.extend(["", "## 非指令误触发", "",
                  "NFTR 为真实 `non_command` 中被预测为四种指令的比例，计算单位为标注片段。", ""])
    for name, result in metrics.items():
        triggers = result["confusion_matrix"][-1][:-1]
        counts = "、".join(f"`{label}` {count}" for label, count in zip(CLASSES, triggers))
        lines.append(
            f"- {MODELS[name]} 为 {result['false_triggers']:,}/{result['negative_samples']:,}"
            f"（{percent(result['negative_ftr'])}），误触发分布为 {counts}。"
        )

    lines.extend([
        "", "## 适用范围", "",
        "Jester 使用独立的约 3 秒手势短片，发布图像高 100 像素，按 12 fps 抽帧。"
        "本地 IPN Hand AVI 是 640×480、约 30 fps 的连续交互录像。"
        "抛手与滑动在起手、轨迹和收手方式上有差异，缩放手势也存在指形和幅度差异。"
        "Jester 来自众包用户的摄像头录制。IPN Hand 也包含杂乱背景、环境中的人物运动和极端光照，"
        "相机距离和手部在画面中的占比随场景变化。"
        "IPN Hand 的 `non_command` 包括指向、点击和其他原始手势，"
        f"Jester 测试子集中该类占 {percent(metadata['jester_test_non_command_fraction'])}。"
        "这些因素均可能影响迁移结果。"
        " [Jester 论文](https://openaccess.thecvf.com/content_ICCVW_2019/papers/HANDS/Materzynska_The_Jester_Dataset_A_Large-Scale_Video_Dataset_of_Human_Gestures_ICCVW_2019_paper.pdf)"
        " [IPN Hand 论文](https://gibranbenitez.github.io/2021_ICPR_IpnHand.pdf)", "",
        "局部帧数差异和时间对齐不确定性见 [数据核查](../../../../docs/ipn_hand_data.md)。"
        "排除的片段会影响非指令类的构成，NFTR 的分母以实际纳入的非指令片段为准。"
        "结果适用于上述本地 AVI 的五分类评估协议。未计算 Generalization Gap 或与官方 IPN Hand 排名比较。", "",
        "## 结果文件", "",
        "- [逐样本概率与预测](predictions.csv) · [汇总指标](summary.csv) · [逐类指标](class_metrics.csv)",
        "- [混淆矩阵数据](confusion_matrices.csv) · [原始计数图](confusion_matrix.png) · "
        "[按真实类别归一化图](normalized_confusion_matrix.png)",
        "- [运行环境与 checkpoint 指纹](metadata.json) · [视频帧数核查](../index/video_audit.csv)",
    ])
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(root, manifest_path, manifest, args, destination):
    samples = [row for row in manifest if row["status"] == "available"]
    if not samples:
        raise ValueError("The manifest contains no available IPN Hand segments")

    JesterCatalog.check_subset_classes(args.jester_root)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    checkpoints = {name: (args.checkpoint_root / name / "best.pth").resolve() for name in MODELS}
    evaluators = {
        name: Evaluator(EvaluationConfig(checkpoint=str(path)), device=args.device)
        for name, path in checkpoints.items()
    }
    environment = next(iter(evaluators.values())).environment
    jester_test = read_csv(args.jester_root / "labels/test.csv")
    jester_negatives = sum(int(row["class_id"]) in NON_COMMAND_INDICES for row in jester_test)
    metadata = {
        "data_root": str(root),
        "expected_samples": EXPECTED_SEGMENTS,
        "manifest_sha256": EvaluationReport.digest(manifest_path),
        "opencv": cv2.__version__,
        "video_decoder": "OpenCV FFmpeg, one-based sequential decoded frame ordinal",
        "sampling": "start + numpy.linspace(0, end - start, 16, dtype=int)",
        "raw_classes": RAW_CLASSES,
        "mapped_classes": CLASSES,
        "raw_command_outputs_in_mapped_order": COMMAND_OUTPUTS,
        "jester_test_non_command_fraction": jester_negatives / len(jester_test),
        "batch_size": args.batch_size,
        "environment": environment,
        "models": {
            name: {
                "checkpoint": str(path),
                "checkpoint_sha256": EvaluationReport.digest(path),
                "epoch": evaluators[name].epoch,
                "jester_validation_macro_f1": evaluators[name].best_f1,
                "config": evaluators[name].training_config.model,
            } for name, path in checkpoints.items()
        },
    }
    predictions = predict(root, samples, evaluators, args.batch_size)
    write_results(destination, manifest, predictions, metadata)
