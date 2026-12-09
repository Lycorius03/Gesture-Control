"""Frame preparation used by the standalone live controller."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from gesture_recognition.data.transforms import VideoPreprocessor

INPUT_SIZE = 224
RESIZE_SHORT = 256

_MEAN_TENSOR = torch.tensor(VideoPreprocessor.MEAN).view(3, 1, 1)
_STD_TENSOR = torch.tensor(VideoPreprocessor.STD).view(3, 1, 1)


def resize_short(image: np.ndarray, short_side: int = RESIZE_SHORT) -> np.ndarray:
    """Resize so the shorter edge becomes short_side, keeping the aspect ratio."""
    height, width = image.shape[:2]
    ratio = short_side / float(min(height, width))
    size = (max(16, int(round(width * ratio))), max(16, int(round(height * ratio))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def center_crop_to_input(image: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Centre crop size x size from a frame already reduced to the training resize."""
    height, width = image.shape[:2]
    top = max(0, int(round((height - size) / 2.0)))
    left = max(0, int(round((width - size) / 2.0)))
    crop = image[top:top + size, left:left + size]
    if crop.shape[0] != size or crop.shape[1] != size:  # tiny source: pad instead
        canvas = np.zeros((size, size, 3), dtype=image.dtype)
        canvas[:crop.shape[0], :crop.shape[1]] = crop
        crop = canvas
    return crop


def frame_to_input(image: np.ndarray) -> torch.Tensor:
    """One stored frame (H, W, 3 uint8 RGB, short side RESIZE_SHORT) -> normalised (3, 224, 224)."""
    crop = center_crop_to_input(image)
    tensor = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1).float().div_(255.0)
    return tensor.sub_(_MEAN_TENSOR).div_(_STD_TENSOR)
