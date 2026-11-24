"""OpenCV camera capture for live gesture control.

The capture object itself is kept small: the application owns the capture
thread, feeds each frame to the segmenter, and never displays or records the
camera image.  Frames are downscaled to a storage width to keep the segment
buffer small; the model still receives the project's 224x224 center crop.
"""

from __future__ import annotations

import cv2
import numpy as np


class CameraStream:
    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        storage_width: int = 640,
    ):
        if index < 0:
            raise ValueError("Camera index must not be negative")
        if width < 1 or height < 1 or fps <= 0:
            raise ValueError("Invalid camera geometry or frame rate")
        if storage_width < 1:
            raise ValueError("storage_width must be positive")

        self.index = index
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps
        self.storage_width = storage_width
        self.capture: cv2.VideoCapture | None = None
        self.actual_width = 0
        self.actual_height = 0
        self.actual_fps = 0.0

    def open(self) -> "CameraStream":
        # Use the platform default backend.  On this Windows machine
        # DirectShow negotiates 10 fps at every resolution, while the default
        # Media Foundation backend delivers 30 fps.
        capture = cv2.VideoCapture(self.index)
        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot open camera {self.index}. Check the index and camera privacy settings."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
        capture.set(cv2.CAP_PROP_FPS, float(self.requested_fps))
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.capture = capture
        self.actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
        return self

    def read(self) -> np.ndarray | None:
        if self.capture is None:
            raise RuntimeError("Camera is not open")
        ok, frame = self.capture.read()
        if not ok or frame is None:
            return None
        if frame.shape[1] > self.storage_width:
            scale = self.storage_width / frame.shape[1]
            size = (self.storage_width, max(1, int(round(frame.shape[0] * scale))))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        return frame

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def describe(self) -> str:
        return (
            f"camera {self.index}: {self.actual_width}x{self.actual_height} "
            f"@ {self.actual_fps:.1f} fps"
        )
