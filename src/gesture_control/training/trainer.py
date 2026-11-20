import torch
from torch import nn
from tqdm import tqdm

from .checkpoint import CheckpointManager
from .experiment import ExperimentLog
from .metrics import ClassificationMetrics
from .runtime import Reproducibility


class Trainer:
    def __init__(self, config, model, extractor):
        self.config = config
        Reproducibility.setup(config.seed)
        self.device, self.amp_enabled, self.amp_dtype = Reproducibility.device_settings(config)

        self.model = model.to(self.device)
        self.extractor = extractor.to(self.device).requires_grad_(False).eval()

        # Use gradient scaling with FP16 仅在 FP16 训练时缩放梯度
        self.scaler = torch.GradScaler(
            device="cuda",
            enabled=self.amp_enabled and self.amp_dtype == torch.float16,
        )
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.AdamW(
            parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.epochs,
        )
        self.criterion = nn.CrossEntropyLoss()

        self.checkpoint = CheckpointManager(config.output_dir)
        self.log = ExperimentLog(config.output_dir)
        self.environment = Reproducibility.environment(
            self.device,
            self.amp_dtype if self.amp_enabled else torch.float32,
        )
        self.history = []
        self.best_f1, self.bad_epochs = float("-inf"), 0

    def run_epoch(self, loader, epoch, training=False):
        self.model.train(training)
        self.extractor.eval()

        metrics = ClassificationMetrics()
        batches = Reproducibility.batches(loader, self.config.seed, epoch)
        phase = "Train" if training else "Validation"
        description = f"Epoch {epoch}/{self.config.epochs} {phase}"

        for video, targets in tqdm(
            batches,
            total=len(loader),
            desc=description,
            unit="batch",
            miniters=1,
            mininterval=0.1,
            dynamic_ncols=True,
            ascii=True,
        ):
            video, targets = video.to(self.device), targets.to(self.device)
            if training:
                self.optimizer.zero_grad(set_to_none=True)

            # Enable gradients only for training 验证时关闭梯度计算
            with torch.set_grad_enabled(training):
                with torch.autocast(
                    self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
                ):
                    # Extract features without gradients 特征提取器不参与反向传播
                    with torch.no_grad():
                        features = self.extractor(video)
                    # Get raw classifier scores 分类头输出各类的原始分数
                    logits = self.model(features)
                    if logits.shape != (targets.shape[0], 6):
                        raise ValueError("Classifier must return raw logits shaped (B, 6)")
                    loss = self.criterion(logits, targets)

                metrics.update(logits, targets, loss)

                if training:
                    self.scaler.scale(loss).backward()
                    # Unscale before clipping 恢复梯度原有尺度后再裁剪
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm,
                        error_if_nonfinite=not self.scaler.is_enabled(),
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
        return metrics.compute()

    def fit(self, train_loader, validation_loader, resume=False):
        start_epoch = 0
        if resume:
            start_epoch = self.checkpoint.load(self, "last.pth", resume=True)
            # Rebuild the log from the checkpoint 用检查点恢复每轮记录
            self.log.history(self.history)
        else:
            self.log.prepare(self.config, self.environment)

        for epoch in range(start_epoch + 1, self.config.epochs + 1):
            if self.bad_epochs >= self.config.patience:
                break
            learning_rate = self.optimizer.param_groups[0]["lr"]
            # Train before validation 先训练一轮，再在验证集上评估
            training = self.run_epoch(train_loader, epoch, training=True)
            validation = self.run_epoch(validation_loader, epoch)

            # Keep the earliest best epoch 得分并列时选最早一轮
            improved = validation["macro_f1"] > self.best_f1
            self.bad_epochs = 0 if improved else self.bad_epochs + 1
            if improved:
                self.best_f1 = validation["macro_f1"]
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": training["loss"],
                    "validation_loss": validation["loss"],
                    "accuracy": validation["accuracy"],
                    "macro_f1": validation["macro_f1"],
                    "learning_rate": learning_rate,
                }
            )
            # Step the scheduler before saving 更新学习率后再保存检查点
            self.scheduler.step()
            self.checkpoint.save(self, epoch, improved)
            self.log.history(self.history)

            print(
                f"Epoch {epoch}/{self.config.epochs} "
                f"train_loss={training['loss']:.5f} val_loss={validation['loss']:.5f} "
                f"accuracy={validation['accuracy']:.4f} "
                f"macro_f1={validation['macro_f1']:.4f}",
                flush=True,
            )
        return self.history
