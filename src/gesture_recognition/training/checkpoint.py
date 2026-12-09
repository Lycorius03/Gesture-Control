import csv
from pathlib import Path

import torch
import yaml

from .config import TrainingConfig
from .runtime import Reproducibility


class CheckpointManager:
    def __init__(self, directory):
        self.directory = Path(directory)

    def prepare(self, config):
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError("Output directory is not empty; resume or choose a new directory")

        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "config.yaml").write_text(
            yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8",
        )

    def write_history(self, rows):
        temporary = self.directory / "history.csv.tmp"
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(self.directory / "history.csv")

    def save(self, trainer, epoch, improved):
        state = {
            "epoch": epoch,
            "model": trainer.model.state_dict(),
            "extractor": trainer.extractor.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.scheduler.state_dict(),
            "scaler": trainer.scaler.state_dict(),
            "best_f1": trainer.best_f1,
            "history": trainer.history,
            "config": trainer.config.to_dict(),
            "environment": trainer.environment,
            "rng": Reproducibility.capture(),
        }

        # Use last to resume and best to evaluate 用最新检查点续训，用最佳检查点评测
        for name in ["best.pth", "last.pth"] if improved else ["last.pth"]:
            temporary = self.directory / (name + ".tmp")
            torch.save(state, temporary)
            # Replace after a complete save 完整写入后再替换旧检查点
            temporary.replace(self.directory / name)

    def resume(self, trainer):
        state = torch.load(self.directory / "last.pth", map_location="cpu", weights_only=True)
        saved_config = TrainingConfig.normalize_fields(state["config"])
        # Check run settings 存档必须对应本次配置
        if saved_config != trainer.config.to_dict():
            raise ValueError("Checkpoint config differs; use the original experiment config")
        if state["environment"] != trainer.environment:
            raise ValueError("Resume requires the same recorded runtime environment")

        trainer.model.load_state_dict(state["model"])
        trainer.extractor.load_state_dict(state["extractor"])
        # Restore training state 续训时还原优化器等状态
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.scheduler.load_state_dict(state["scheduler"])
        trainer.scaler.load_state_dict(state["scaler"])
        trainer.best_f1 = state["best_f1"]
        trainer.history = state["history"]
        Reproducibility.restore(state["rng"])
        return state["epoch"]
