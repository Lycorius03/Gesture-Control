import torch
from sklearn.metrics import accuracy_score, f1_score


class ClassificationMetrics:
    def __init__(self, num_classes=6):
        self.classes = list(range(num_classes))
        self.loss_sum = 0.0
        self.targets = []
        self.predictions = []

    def update(self, logits, targets, loss):
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite logits or loss")

        # Weight loss by batch size 按每批实际样本数加权损失
        self.loss_sum += loss.item() * targets.numel()
        # Collect predictions for the epoch 汇总整轮的预测和真实标签
        self.targets.extend(targets.detach().cpu().tolist())
        self.predictions.extend(logits.detach().argmax(1).cpu().tolist())

    def compute(self):
        if not self.targets:
            raise ValueError("Cannot evaluate an empty loader")
        # Macro-F1 over all classes 所有类别都参与平均
        macro_f1 = f1_score(
            self.targets,
            self.predictions,
            labels=self.classes,
            average="macro",
            zero_division=0,
        )
        return {
            "loss": self.loss_sum / len(self.targets),
            "accuracy": float(accuracy_score(self.targets, self.predictions)),
            "macro_f1": float(macro_f1),
        }
