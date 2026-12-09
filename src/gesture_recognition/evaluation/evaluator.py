import warnings
from dataclasses import dataclass
from pathlib import Path

import torch

from gesture_recognition.features import MobileNetFeatureExtractor
from gesture_recognition.training.config import TrainingConfig

from .temporal import frame_orders


@dataclass(frozen=True)
class Checkpoint:
    stage: int
    model: str
    path: Path


class Evaluator:
    def __init__(self, checkpoint, device, frame_batch_size):
        state = torch.load(checkpoint.path, map_location="cpu", weights_only=True)
        config = TrainingConfig.from_dict(state["config"])
        # Pre-norm attention does not use the nested-tensor fast path.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="enable_nested_tensor is True.*")
            self.model = config.build_model()
        self.extractor = MobileNetFeatureExtractor(frame_batch_size, pretrained=False)
        self.model.load_state_dict(state["model"])
        self.extractor.load_state_dict(state["extractor"])

        self.device = torch.device(device)
        self.model.eval().to(self.device)
        self.extractor.eval().to(self.device)
        self.identity = {
            "model": checkpoint.model,
            "checkpoint_stage": checkpoint.stage,
            "checkpoint": checkpoint.path.as_posix(),
            "checkpoint_bytes": checkpoint.path.stat().st_size,
            "checkpoint_epoch": state["epoch"],
        }

    @property
    def architecture(self):
        return type(self.model).__name__

    def autocast(self, precision="bf16_amp"):
        dtype = torch.float16 if precision == "fp16_amp" else torch.bfloat16
        return torch.autocast(self.device.type, dtype=dtype, enabled=precision != "fp32")

    def classify(self, features, precision="bf16_amp"):
        with self.autocast(precision):
            return self.model(features)

    def forward(self, video, precision="bf16_amp"):
        with self.autocast(precision):
            return self.model(self.extractor(video))


def share_extractors(evaluators):
    representatives = []
    for evaluator in evaluators:
        weights = evaluator.extractor.state_dict()
        for extractor, reference in representatives:
            if weights.keys() == reference.keys() and all(
                torch.equal(value, reference[key]) for key, value in weights.items()
            ):
                evaluator.extractor = extractor
                break
        else:
            representatives.append((evaluator.extractor, weights))


@torch.inference_mode()
def predict_batch(evaluators, videos, samples, temporal_seed=None, precision="bf16_amp"):
    videos = videos.to(evaluators[0].device)
    orders = ()
    if temporal_seed is not None:
        orders = frame_orders(samples, videos.shape[1], temporal_seed, videos.device)

    # Share features only across checkpoints with identical frozen weights.
    features_by_extractor = {}
    for evaluator in evaluators:
        extractor = evaluator.extractor
        if extractor not in features_by_extractor:
            with evaluator.autocast(precision):
                features_by_extractor[extractor] = extractor(videos)
        features = features_by_extractor[extractor]
        logits = evaluator.classify(features, precision).float().cpu()
        if logits.shape != (len(samples), 6) or not torch.isfinite(logits).all():
            raise ValueError(f"Expected finite six-class logits from {evaluator.identity['checkpoint']}")

        predictions = []
        for order in orders:
            index = order.unsqueeze(-1).expand_as(features)
            shuffled = evaluator.classify(features.gather(1, index), precision)
            predictions.append(shuffled.argmax(dim=1))
        temporal = torch.stack(predictions).cpu() if predictions else None
        yield logits, temporal
