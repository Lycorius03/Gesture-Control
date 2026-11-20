from pathlib import Path

import torch

from .runtime import Reproducibility


class CheckpointManager:
    def __init__(self, directory):
        self.directory = Path(directory)

    def save(self, trainer, epoch, improved):
        state = {
            "epoch": epoch,
            "model": trainer.model.state_dict(),
            "extractor": trainer.extractor.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.scheduler.state_dict(),
            "scaler": trainer.scaler.state_dict(),
            "best_f1": trainer.best_f1,
            "bad_epochs": trainer.bad_epochs,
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

    def load(self, trainer, name, resume=False):
        state = torch.load(self.directory / name, map_location="cpu", weights_only=True)
        # Check run settings 存档必须对应本次配置
        if state["config"] != trainer.config.to_dict():
            raise ValueError("Checkpoint config differs; use the original experiment config")
        if resume and state["environment"] != trainer.environment:
            raise ValueError("Resume requires the same recorded runtime environment")

        trainer.model.load_state_dict(state["model"])
        trainer.extractor.load_state_dict(state["extractor"])
        # Restore training state 续训时还原优化器等状态
        if resume:
            trainer.optimizer.load_state_dict(state["optimizer"])
            trainer.scheduler.load_state_dict(state["scheduler"])
            trainer.scaler.load_state_dict(state["scaler"])
            trainer.best_f1 = state["best_f1"]
            trainer.bad_epochs = state["bad_epochs"]
            trainer.history = state["history"]
            Reproducibility.restore(state["rng"])
        return state["epoch"]
