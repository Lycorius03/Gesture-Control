from dataclasses import replace
from pathlib import Path

import torch

from ..data.catalog import JesterCatalog
from ..data.dataset import jester_loader
from ..features import MobileNetFeatureExtractor
from ..models.gesture_former import GestureFormerClassifier
from . import Trainer, TrainingConfig
from .runtime import Reproducibility


MODELS = {
    "gesture_mlp": {
        "target": "gesture_recognition.models.gesture_mlp:MLPClassifier",
        "kwargs": {},
    },
    "gesture_former_0_0": {
        "target": "gesture_recognition.training.stage2:build_former",
        "kwargs": {"attention_dropout": 0.0},
    },
    "gesture_former_0_05": {
        "target": "gesture_recognition.training.stage2:build_former",
        "kwargs": {"attention_dropout": 0.05},
    },
}


def build_former(attention_dropout):
    model = GestureFormerClassifier()
    model.encoder_layer.self_attn.dropout = attention_dropout
    for layer in model.transformer.layers:
        layer.self_attn.dropout = attention_dropout
    return model


def train_stage2(project, names, resume=False):
    settings = TrainingConfig.load(project / "configs/train_stage2.yaml", project)
    JesterCatalog.check_subset_classes(settings.data_root)
    train_loader, validation_loader = (
        jester_loader(settings.data_root, split, settings.batch_size, settings.num_workers)
        for split in ("train", "validation")
    )

    for name in names:
        config = replace(
            settings,
            model=MODELS[name],
            output_dir=str(Path(settings.output_dir) / name),
        )
        Reproducibility.setup(config.seed)
        model = config.build_model()
        extractor = MobileNetFeatureExtractor(config.frame_batch_size, pretrained=False)
        if not resume:
            checkpoint = project / "artifacts/results" / name / "best.pth"
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(weights["model"])
            extractor.load_state_dict(weights["extractor"])
            del weights
            print(f"Stage 2 {name} starts from {checkpoint}", flush=True)

        trainer = Trainer(config, model, extractor)
        trainer.fit(train_loader, validation_loader, resume)
