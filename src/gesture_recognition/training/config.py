import math
from dataclasses import asdict, dataclass, field
from importlib import import_module
from pathlib import Path

import yaml
from torch import nn


@dataclass
class TrainingConfig:
    model: dict = field(default_factory=lambda: {"target": None, "kwargs": {}})

    data_root: str = "data/jester_subset"
    output_dir: str = "artifacts/results/experiment"

    batch_size: int = 64
    num_workers: int = 0
    frame_batch_size: int = 64

    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 80
    max_grad_norm: float = 1.0

    seed: int = 42
    amp: bool = True
    device: str = "auto"

    def __post_init__(self):
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")

        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")

        for name in ("learning_rate", "weight_decay", "max_grad_norm"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0 or (name != "weight_decay" and value == 0):
                raise ValueError(f"Invalid {name}")

        if type(self.amp) is not bool or self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Expected boolean amp and auto/cpu/cuda device")
        if not isinstance(self.model, dict) or set(self.model) != {"target", "kwargs"}:
            raise ValueError("model must contain target and kwargs")

    @staticmethod
    def normalize_fields(values):
        fields = values.copy()
        # Normalize archived configs without rewriting the experiment files.
        fields.pop("patience", None)
        model = fields.get("model")
        target = model.get("target") if isinstance(model, dict) else None
        legacy_prefix = "gesture_control."
        if isinstance(target, str) and target.startswith(legacy_prefix):
            target = "gesture_recognition." + target.removeprefix(legacy_prefix)
            fields["model"] = {**model, "target": target}
        return fields

    @classmethod
    def from_dict(cls, values):
        return cls(**cls.normalize_fields(values))

    @classmethod
    def load(cls, path, project):
        with Path(path).open(encoding="utf-8") as stream:
            config = cls.from_dict(yaml.safe_load(stream))

        for name in ("data_root", "output_dir"):
            value = getattr(config, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty path")
            setattr(config, name, str((Path(project) / value).resolve()))
        return config

    def to_dict(self):
        return asdict(self)

    def build_model(self):
        target = self.model["target"]
        if not target:
            raise ValueError("Set model.target to your classifier's module:ClassName")
        # Load the configured classifier 按模块名和类名加载分类器
        module, name = target.split(":")
        model = getattr(import_module(module), name)(**self.model["kwargs"])
        if not isinstance(model, nn.Module):
            raise TypeError("The classifier must be a torch.nn.Module")
        return model
