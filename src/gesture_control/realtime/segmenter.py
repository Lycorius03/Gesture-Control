"""Motion segmentation and temporal sampling for live inference.

The training clips contain 16 frames sampled uniformly over a complete action,
including the rest before and after it.  A live camera cannot simply take the
latest 16 frames: at 30 fps that is only about 0.5 s, while the training clips
span about 1.2 s.  This module therefore cuts one complete motion segment out of
the stream and samples 16 frames over that segment.

The segmenter is deliberately not part of the classifier.  It only decides when
a complete action exists; GestureFormer always performs the classification.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


def uniform_sample(
    frames: Sequence[np.ndarray],
    timestamps: Sequence[float],
    count: int = 16,
) -> tuple[list[np.ndarray], list[int]]:
    """Sample count frames uniformly in time, including both endpoints.

    This mirrors the dataset builder's uniform sampling over a complete clip.
    Time-based sampling is used instead of a fixed frame offset so dropped
    camera frames do not shorten the covered action.
    """
    if len(frames) != len(timestamps):
        raise ValueError("frames and timestamps must have the same length")
    if not frames:
        raise ValueError("Cannot sample an empty segment")
    if count < 1:
        raise ValueError("count must be positive")

    targets = np.linspace(float(timestamps[0]), float(timestamps[-1]), count)
    indices: list[int] = []
    cursor = 0
    last = len(frames) - 1

    for target in targets:
        while (
            cursor < last
            and abs(float(timestamps[cursor + 1]) - target)
            <= abs(float(timestamps[cursor]) - target)
        ):
            cursor += 1
        # Keep indices strictly increasing when frame spacing is irregular.
        if indices and cursor <= indices[-1]:
            cursor = indices[-1] + 1
        indices.append(min(cursor, last))

    # A badly clustered stream can leave duplicates at the tail.  When there
    # are enough frames, fall back to index sampling, which is exactly what the
    # training subset builder uses.  When the camera is slower than 16 fps a
    # normal segment can contain fewer than 16 frames; duplicates are intentional
    # and preserve the real time span instead of dropping the gesture.
    if len(frames) >= count and len(set(indices)) != count:
        indices = list(np.linspace(0, last, count, dtype=int))

    return [frames[index] for index in indices], indices


@dataclass(frozen=True)
class Segment:
    """One complete motion segment, from leading rest to trailing rest."""

    frames: tuple[np.ndarray, ...]
    timestamps: tuple[float, ...]
    reason: str

    @property
    def duration(self) -> float:
        return self.timestamps[-1] - self.timestamps[0]

    def sample(
        self,
        count: int = 16,
        max_seconds: float | None = None,
    ) -> tuple[list[np.ndarray], list[int]]:
        """Sample the segment, optionally only its leading active window.

        The natural return stroke can be much later than the active stroke.  A
        window of about 1.1 s keeps the leading rest and the active stroke but
        drops most of the return, which otherwise can be classified as the
        opposite scroll direction.
        """
        if max_seconds is None or self.duration <= max_seconds:
            return uniform_sample(self.frames, self.timestamps, count)

        end = self.timestamps[0] + max_seconds
        keep = 0
        for index, timestamp in enumerate(self.timestamps):
            if timestamp > end:
                break
            keep = index + 1
        keep = max(keep, 2)
        return uniform_sample(
            self.frames[:keep],
            self.timestamps[:keep],
            count,
        )


class MotionSegmenter:
    """Cut complete actions out of a live camera stream.

    A cheap frame-difference signal detects hand motion.  After sustained
    motion starts, the segment keeps a short pre-roll, every live frame, and a
    short post-roll.  When the hand has been still for end_silence seconds the
    segment is emitted once.  Classifying one complete segment removes the
    "same action recognized as two opposite actions" failure of sliding
    windows, and it makes the model see the retraction as part of the clip,
    just as it did during training.
    """

    def __init__(
        self,
        *,
        fps: float = 30.0,
        pre_roll: float = 0.35,
        end_silence: float = 0.35,
        max_duration: float = 2.20,
        min_duration: float = 0.60,
        start_frames: int = 2,
        area_floor: float = 0.008,
        baseline_factor: float = 2.0,
        diff_threshold: int = 10,
        motion_interval: float = 0.10,
    ):
        if fps <= 0:
            raise ValueError("fps must be positive")
        if pre_roll < 0 or end_silence <= 0 or max_duration <= 0 or min_duration <= 0:
            raise ValueError("Segment durations must be positive")
        if start_frames < 1:
            raise ValueError("start_frames must be at least one")
        if not 0 < area_floor < 1:
            raise ValueError("area_floor must be in (0, 1)")
        if baseline_factor <= 0 or diff_threshold <= 0:
            raise ValueError("baseline_factor and diff_threshold must be positive")
        if motion_interval <= 0:
            raise ValueError("motion_interval must be positive")

        self.fps = fps
        self.pre_roll = pre_roll
        self.end_silence = end_silence
        self.max_duration = max_duration
        self.min_duration = min_duration
        self.start_frames = start_frames
        self.area_floor = area_floor
        self.baseline_factor = baseline_factor
        self.diff_threshold = diff_threshold
        self.motion_interval = motion_interval

        # Only pre-roll needs to be retained while waiting for motion.
        self._recent: deque[tuple[float, np.ndarray]] = deque(
            maxlen=max(30, int((pre_roll + 1.0) * fps))
        )
        self._areas: deque[float] = deque(
            maxlen=max(30, int(3.0 / motion_interval))
        )
        self._motion_gray: np.ndarray | None = None
        self._motion_time: float | None = None

        self._state = "waiting"
        self._run = 0
        self._segment: list[tuple[float, np.ndarray]] | None = None
        self._segment_start: float | None = None
        self._last_motion: float | None = None
        self._still_since: float | None = None

        self.last_area = 0.0
        self.last_threshold = area_floor

    @property
    def state(self) -> str:
        return self._state

    def add(self, timestamp: float, frame: np.ndarray) -> Segment | None:
        """Add one camera frame and return a completed segment, if any."""
        if frame is None or frame.size == 0:
            raise ValueError("Empty camera frame")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)

        # Compare against a frame about motion_interval old, not the previous
        # frame.  At 30 fps consecutive frames move too little and fall below
        # the motion threshold; at 10 fps this naturally uses every frame.
        area = self.last_area
        if self._motion_gray is None or self._motion_time is None:
            self._motion_gray = gray
            self._motion_time = timestamp
        elif timestamp - self._motion_time >= self.motion_interval:
            difference = cv2.absdiff(gray, self._motion_gray)
            area = float(np.count_nonzero(difference > self.diff_threshold)) / difference.size
            self._motion_gray = gray
            self._motion_time = timestamp
            self._areas.append(area)

        baseline = (
            float(np.percentile(self._areas, 20))
            if len(self._areas) >= 15
            else 0.0
        )
        threshold = max(self.area_floor, baseline * self.baseline_factor + 0.003)
        motion = area > threshold
        self.last_area = area
        self.last_threshold = threshold

        self._recent.append((timestamp, frame))
        # Keep a little more than the pre-roll so dropped frames do not erase it.
        while self._recent and self._recent[0][0] < timestamp - self.pre_roll - 0.5:
            self._recent.popleft()

        if self._state == "waiting":
            self._run = self._run + 1 if motion else 0
            if self._run >= self.start_frames:
                # Start from the leading rest, not from the first moving frame.
                self._segment = [
                    (time, image)
                    for time, image in self._recent
                    if time >= timestamp - self.pre_roll
                ]
                self._segment_start = self._segment[0][0]
                self._last_motion = timestamp
                self._state = "recording"
                self._run = 0
            return None

        if self._state == "recording":
            assert self._segment is not None
            self._segment.append((timestamp, frame))
            if motion:
                self._last_motion = timestamp

            if timestamp - self._last_motion >= self.end_silence:
                return self._finish("silence")
            if timestamp - self._segment_start >= self.max_duration:
                return self._finish("max_duration")
            return None

        # After a maximum-length segment the hand may still be moving.  Wait
        # for a real pause before starting another segment; this prevents a
        # long continuous motion from being chopped into repeated triggers.
        if motion:
            self._still_since = None
        elif self._still_since is None:
            self._still_since = timestamp
        elif timestamp - self._still_since >= self.end_silence:
            self._state = "waiting"
            self._still_since = None
        return None

    def _finish(self, reason: str) -> Segment | None:
        assert self._segment is not None
        frames = tuple(image for _, image in self._segment)
        times = tuple(time for time, _ in self._segment)
        duration = times[-1] - times[0]

        self._segment = None
        self._segment_start = None
        if reason == "max_duration":
            self._state = "rearm"
            self._still_since = None
        else:
            self._state = "waiting"

        # At 10 fps a normal 1.2 s gesture has only 12 frames.  Do not drop
        # it: Segment.sample repeats the nearest frames to fill 16 slots.
        if duration < self.min_duration or len(frames) < 4:
            return None
        return Segment(frames, times, reason)
