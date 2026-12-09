"""Motion description per frame: the auxiliary signal used for action boundaries.

The checkpoints decide the gesture class; this module only measures *when* and *how much*
the user is moving.  Everything runs on a small grayscale copy, so it costs a few
milliseconds per frame.

Two regions are measured:

* the whole moving region (frame differencing / dense optical flow thresholded above the
  sensor noise floor) - tells whether anything happens at all;
* the "hot" region, i.e. the 15% fastest pixels.  In a room scene the hand is by far the
  fastest object, so this region follows the hand and gives a much cleaner velocity than
  the frame-wide median.

Per frame it yields the hot-region speed, vertical velocity, normalised centroid
and spread that feed action segmentation and trajectory fusion.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SHORT_SIDE = 180
HOT_FRACTION = 0.15


@dataclass
class MotionState:
    index: int
    timestamp: float
    hot_energy: float
    speed_v: float
    center: tuple[float, float]
    spread: tuple[float, float]


ZERO = dict(hot_energy=0.0, speed_v=0.0, center=(0.5, 0.5), spread=(0.0, 0.0))


class MotionAnalyzer:
    def __init__(self, short_side: int = SHORT_SIDE, min_speed: float = 20.0,
                 noise_gain: float = 3.0, hot_fraction: float = HOT_FRACTION,
                 side_margin: float = 0.145, max_speed: float = 4200.0):
        self.short_side = short_side
        self.min_speed = min_speed
        self.noise_gain = noise_gain
        self.hot_fraction = hot_fraction
        self.side_margin = side_margin
        self.max_speed = max_speed
        self.previous = None
        self.previous_time = None

    def _small(self, gray: np.ndarray) -> np.ndarray:
        height, width = gray.shape
        ratio = self.short_side / float(min(height, width))
        size = (max(16, int(round(width * ratio))), max(16, int(round(height * ratio))))
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    def update(self, rgb: np.ndarray, index: int, timestamp: float) -> MotionState:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        small = self._small(gray)

        if self.previous is None or self.previous.shape != small.shape or self.previous_time is None:
            self.previous, self.previous_time = small, timestamp
            return MotionState(index, timestamp, **ZERO)

        dt = float(timestamp - self.previous_time)
        if dt <= 1e-4:
            return MotionState(index, timestamp, **ZERO)
        flow = cv2.calcOpticalFlowFarneback(self.previous, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        self.previous, self.previous_time = small, timestamp

        # Calibrated at 1080p. Express velocity in the same units at any capture size.
        to_speed = 1080.0 / min(small.shape) / dt
        u = flow[:, :, 0] * to_speed
        v = flow[:, :, 1] * to_speed
        speed = np.linalg.norm(flow, axis=2) * to_speed

        # Static background dominates the median, so it estimates sensor noise.
        noise_floor = float(np.median(speed))
        threshold = max(self.min_speed, noise_floor * self.noise_gain)
        # Screen borders and bright window edges can dominate the fastest pixels.
        mask = (speed > threshold) & (speed < self.max_speed)
        margin = int(round(speed.shape[1] * self.side_margin))
        if margin:
            mask[:, :margin] = False
            mask[:, -margin:] = False
        if float(mask.mean()) < 1e-4:
            return MotionState(index, timestamp, **ZERO)

        # The hand is the fastest object: keep the top fraction of moving pixels.
        moving = speed[mask]
        hot_threshold = max(threshold, float(np.quantile(moving, 1.0 - self.hot_fraction)))
        hot = mask & (speed >= hot_threshold)
        if hot.sum() < 8:
            hot = mask
        hot_energy = float(speed[hot].mean())
        speed_v = float(np.median(v[hot]))

        height, width = speed.shape
        weight = np.where(hot, speed, 0.0)
        total = float(weight.sum()) or 1.0
        columns = np.arange(width, dtype=np.float32)
        rows = np.arange(height, dtype=np.float32)
        col_mass, row_mass = weight.sum(axis=0), weight.sum(axis=1)
        cx = float((col_mass * columns).sum() / total) / width
        cy = float((row_mass * rows).sum() / total) / height
        sx = float(np.sqrt(max((col_mass * (columns - cx * width) ** 2).sum() / total, 0.0))) / width
        sy = float(np.sqrt(max((row_mass * (rows - cy * height) ** 2).sum() / total, 0.0))) / height

        return MotionState(index, timestamp, hot_energy, speed_v, (cx, cy), (sx, sy))
