"""GestureFormer checkpoint loading and single-clip inference.

The checkpoint stores the frozen MobileNet feature extractor and the
GestureFormerClassifier separately, exactly as the training and evaluation code
uses them.  Both parts are imported from the existing project; no model
definition is copied or changed.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torchvision import tv_tensors

from ..data.catalog import JesterCatalog
from ..data.transforms import VideoPreprocessor
from ..features import MobileNetFeatureExtractor
from ..training.config import TrainingConfig

CLASS_NAMES = JesterCatalog.TARGET_CLASSES
if len(CLASS_NAMES) != 6:
    raise RuntimeError(f"Expected six target classes, got {len(CLASS_NAMES)}")


@dataclass(frozen=True)
class Prediction:
    """Six-class softmax result for one 16-frame clip."""

    class_id: int
    class_name: str
    confidence: float
    probabilities: tuple[float, ...]


class GestureRecognizer:
    """Load the trained model once and classify 16-frame segments."""

    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state = torch.load(path, map_location="cpu", weights_only=True)
        config = TrainingConfig(**state["config"])

        # The project model sets norm_first=True, which makes PyTorch emit a
        # harmless nested-tensor warning during construction.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="enable_nested_tensor is True.*")
            classifier = config.build_model()

        extractor = MobileNetFeatureExtractor(
            config.frame_batch_size,
            pretrained=False,
        )
        classifier.load_state_dict(state["model"])
        extractor.load_state_dict(state["extractor"])

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.classifier = classifier.to(self.device).eval()
        self.extractor = extractor.to(self.device).eval()
        self.preprocess = VideoPreprocessor(training=False)

        self.checkpoint = path
        self.epoch = int(state.get("epoch", -1))
        self.best_f1 = float(state.get("best_f1", float("nan")))
        self.input_shape = (16, 3, 224, 224)

    def warmup(self) -> float:
        """Run one dummy forward pass to initialize CUDA and cuDNN."""
        video = torch.zeros((1, *self.input_shape), dtype=torch.float32, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            self.classifier(self.extractor(video))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    def predict(self, frames: Sequence[np.ndarray]) -> Prediction:
        """Classify exactly 16 RGB/BGR frames from one segment."""
        if len(frames) != 16:
            raise ValueError(f"Expected 16 frames, got {len(frames)}")

        # OpenCV supplies BGR; the shared preprocessor was trained on RGB PIL
        # images, so convert before resizing and normalizing.
        rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
        array = np.stack(rgb)
        video = torch.from_numpy(array).permute(0, 3, 1, 2)
        batch = self.preprocess(tv_tensors.Video(video)).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.classifier(self.extractor(batch))
            probabilities = torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()

        class_id = int(np.argmax(probabilities))
        return Prediction(
            class_id=class_id,
            class_name=CLASS_NAMES[class_id],
            confidence=float(probabilities[class_id]),
            probabilities=tuple(float(value) for value in probabilities),
        )
