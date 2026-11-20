from collections import deque
from time import monotonic

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import tv_tensors

from .data.transforms import VideoPreprocessor
from .features import MobileNetFeatureExtractor
from .training.config import TrainingConfig


def load_clip_model(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = TrainingConfig(**state["config"])
    extractor = MobileNetFeatureExtractor(config.frame_batch_size, pretrained=False)
    classifier = config.build_model()
    extractor.load_state_dict(state["extractor"])
    classifier.load_state_dict(state["model"])
    return nn.Sequential(extractor, classifier)


def predict_clip(model, x):
    device = next(model.parameters(), x).device
    if device.type == "cpu" and torch.cuda.is_available():
        device = torch.device("cuda")
        model.to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(x.to(device))
        probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)
        return logits, probabilities


def predict_proba(model, x):
    return predict_clip(model, x)[1]


def camera_predictions(model, *, camera_index=0, window_frames=32):
    """Yield (clip timestamp, logits, probabilities) once the frame window is full."""
    if window_frames < 16:
        raise ValueError("The camera window must contain at least 16 frames")
    window = deque(maxlen=window_frames)
    indices = np.linspace(0, window_frames - 1, 16, dtype=int)
    preprocess = VideoPreprocessor(training=False)

    camera = cv2.VideoCapture(camera_index)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            timestamp = monotonic()
            window.append(frame)
            if len(window) < window_frames:
                continue

            rgb_frames = [cv2.cvtColor(window[index], cv2.COLOR_BGR2RGB) for index in indices]
            # OpenCV frames are HWC; the shared preprocessor expects TCHW.
            frames = torch.from_numpy(np.stack(rgb_frames)).permute(0, 3, 1, 2)
            video = tv_tensors.Video(frames)
            batch = preprocess(video).unsqueeze(0)
            logits, probabilities = predict_clip(model, batch)
            yield timestamp, logits, probabilities
    finally:
        camera.release()
