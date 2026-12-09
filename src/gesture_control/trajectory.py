"""Causal foreground measurements for disambiguating a swipe from hand expansion."""
from collections import deque

import cv2
import numpy as np


class HandTrajectory:
    def __init__(self):
        self.background = None
        self.observations = deque()
        self.previous_time = None
        self.kernel = np.ones((3, 3), np.uint8)

    def update(self, rgb, state):
        scale = 112 / min(rgb.shape[:2])
        small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self.background is None or self.background.shape != small.shape:
            self.background = small.astype(np.float32)
            self.observations.clear()
        timestamp = state.timestamp
        dt = timestamp - self.previous_time if self.previous_time is not None else 0.0
        self.previous_time = timestamp
        difference = cv2.absdiff(small, cv2.convertScaleAbs(self.background)).max(axis=2)
        cv2.accumulateWeighted(small, self.background, np.clip(dt / 5, 0, 0.1))
        while self.observations and self.observations[0][0] < timestamp - 4:
            self.observations.popleft()

        # Colour is only a proposal. Associate moving foreground with the optical flow.
        mask = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_RGB2YCrCb),
                           (36, 132, 74), (255, 182, 134))
        mask[difference <= 20] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        if count <= 1:
            return
        height, width = mask.shape
        centers = centers[1:] / (width, height)
        distance = (centers - state.center) * (width / height, 1)
        area = stats[1:, cv2.CC_STAT_AREA]
        support = np.minimum(area, 0.04 * height**2) * np.exp(-(distance**2).sum(axis=1) / 0.04)
        best = int(support.argmax())
        if area[best] >= 0.0025 * width * height:
            x, y = centers[best]
            span = stats[best + 1, cv2.CC_STAT_WIDTH] / height
            self.observations.append((timestamp, state.index, x, y, span))

    def evidence(self, onset):
        points = np.array([p for p in self.observations if p[1] >= onset and p[4] > 0.04])
        if len(points) < 6:
            return None
        # Reject jumps to other foreground objects and observations clipped by the frame.
        horizontal = points[:, 2]
        nearby = np.abs(horizontal[:, None] - horizontal) < 0.09
        points = points[nearby[nearby.sum(axis=0).argmax()]]
        points = points[(points[:, 3] > 0.08) & (points[:, 3] < 0.92)]
        if len(points) < 6:
            return None
        elapsed = points[:, 0] - points[0, 0]
        start = points[(elapsed >= 0.1) & (elapsed <= 0.45)]
        end = points[(elapsed >= 0.6) & (elapsed <= 1.0)]
        if min(len(start), len(end)) < 2:
            return None
        y0, width0 = np.median(start[:, 3:], axis=0)
        y1, width1 = np.median(end[:, 3:], axis=0)
        vertical = (y1 - y0) / 0.16
        expansion = np.log(width1 / width0) / 0.32
        cues = np.array([-vertical, vertical, expansion, -expansion])
        winner = int(cues.argmax())
        lead = cues[winner] - np.partition(cues, -2)[-2]
        strength = np.clip(2 * (cues[winner] - 0.45), 0, 1) * np.clip(2 * lead, 0, 1)
        return winner, strength, cues[winner]

    def late_swipe(self, onset: int, timestamp: float) -> np.ndarray:
        """Measure a vertical stroke from a steady hand position."""
        points = np.array([
            observation for observation in self.observations
            if observation[1] >= onset and observation[0] >= timestamp - 1.03
            and observation[4] > 0.04 and 0.07 < observation[3] < 0.90
        ])
        support = np.zeros(2, dtype=np.float32)
        if len(points) < 7:
            return support

        horizontal = points[:, 2]
        same_hand = np.abs(horizontal[:, None] - horizontal) < 0.075
        points = points[same_hand[same_hand.sum(axis=0).argmax()]]
        if len(points) < 7:
            return support

        times = points[:, 0]
        for anchor in times[(times >= timestamp - 0.77) & (times <= timestamp - 0.24)]:
            before = points[(times >= anchor - 0.19) & (times <= anchor), 2:]
            after = points[(times >= anchor + 0.22) & (times <= anchor + 0.56), 2:]
            if min(len(before), len(after)) < 2:
                continue
            start_x, start_y, start_width = np.median(before, axis=0)
            end_x, end_y, end_width = np.median(after, axis=0)
            if abs(end_x - start_x) > 0.06 or abs(np.log(end_width / start_width)) >= 0.20:
                continue
            if np.ptp(before[:, 1]) > 0.055 or np.ptp(before[:, 2]) / start_width > 0.22:
                continue

            delta_y = end_y - start_y
            direction = int(delta_y > 0)  # Checkpoint order: upward, downward.
            score = np.clip((abs(delta_y) - 0.13) / 0.11, 0, 1)
            support[direction] = max(support[direction], score)
        return support
