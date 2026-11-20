from gesture_control.control.prediction_processor import CLASS_NAMES


def mock_logits(class_name: str | None, peak=8.0) -> list[float]:
    """Create one six-class logit vector, with None producing uniform uncertainty."""
    logits = [0.0] * len(CLASS_NAMES)
    if class_name is not None:
        logits[CLASS_NAMES.index(class_name)] = peak
    return logits
