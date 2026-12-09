import torch
from torch import nn

from gesture_recognition.features import MobileNetFeatureExtractor
from gesture_recognition.models.gesture_former import GestureFormerClassifier

from .config import Config


class ControlModel(nn.Module):
    def __init__(self, frame_batch_size: int):
        super().__init__()
        self.feature_extractor = MobileNetFeatureExtractor(frame_batch_size, pretrained=False)
        self.classifier = GestureFormerClassifier()

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


def load_model(config: Config, device: torch.device) -> ControlModel:
    state = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
    model = ControlModel(config.encoding_batch)
    model.feature_extractor.load_state_dict(state["extractor"])
    model.classifier.load_state_dict(state["model"])
    return model.eval().to(device)
