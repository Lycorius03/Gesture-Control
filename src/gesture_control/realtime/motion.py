"""Small vertical-motion diagnostic for live segments.

This is not used for classification.  It only reports the dominant vertical
direction of the moving hand so a live test can distinguish "the model saw the
wrong stroke" from "the model misclassified the right stroke".
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def vertical_motion(frames: Sequence[np.ndarray]) -> tuple[str, float]:
    """Return ("up"|"down"|"flat", slope) for the hand's vertical movement.

    Positive slope means image y increases: the hand moves down.  The estimate
    is the weighted centroid of changed pixels; it is intentionally cheap and
    is only a diagnostic, not a classifier.
    """
    previous = None
    ys: list[float] = []
    ts: list[float] = []

    for index, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        if previous is not None:
            difference = cv2.absdiff(gray, previous)
            mask = difference > 15
            if int(mask.sum()) > 20:
                rows, _ = np.nonzero(mask)
                weights = difference[mask].astype(np.float32)
                ys.append(float(np.average(rows, weights=weights)))
                ts.append(float(index))
        previous = gray

    if len(ys) < 3:
        return "flat", 0.0

    slope = float(np.polyfit(ts, ys, 1)[0])
    if slope > 0.02:
        return "down", slope
    if slope < -0.02:
        return "up", slope
    return "flat", slope
