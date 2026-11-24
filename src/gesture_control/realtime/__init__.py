"""Live gesture recognition and Windows input control.

This package only adds realtime inference, motion segmentation and native input
injection.  Model, preprocessing and class definitions are imported from the
existing research code.
"""

from .control import Action, Trigger, TriggerPolicy, WindowsInput
from .recognizer import CLASS_NAMES, GestureRecognizer, Prediction
from .segmenter import MotionSegmenter, Segment, uniform_sample

__all__ = [
    "Action",
    "CLASS_NAMES",
    "GestureRecognizer",
    "MotionSegmenter",
    "Prediction",
    "Segment",
    "Trigger",
    "TriggerPolicy",
    "WindowsInput",
    "uniform_sample",
]
