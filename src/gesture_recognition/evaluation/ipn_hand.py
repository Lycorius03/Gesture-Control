import torch
from torchvision.tv_tensors import Video

from gesture_recognition.data.catalog import JesterCatalog
from gesture_recognition.data.ipn_hand import CLASSES, iter_clips
from gesture_recognition.data.transforms import VideoPreprocessor

from .metrics import EvaluationMetrics


RAW_CLASSES = JesterCatalog.TARGET_CLASSES
COMMAND_OUTPUTS = (
    next(name for name, originals, _ in JesterCatalog.GROUPS if "Swiping Up" in originals),
    next(name for name, originals, _ in JesterCatalog.GROUPS if "Swiping Down" in originals),
    "zoom_in",
    "zoom_out",
)
COMMAND_INDICES = [RAW_CLASSES.index(name) for name in COMMAND_OUTPUTS]
NON_COMMAND_INDICES = [RAW_CLASSES.index(name) for name in ("no_gesture", "other")]


class IPNHandMetrics(EvaluationMetrics):
    CLASSES = CLASSES


def probabilities(logits):
    raw = logits.float().softmax(dim=1)
    non_command = raw[:, NON_COMMAND_INDICES].sum(dim=1, keepdim=True)
    return raw, torch.cat((raw[:, COMMAND_INDICES], non_command), dim=1)


def batches(root, samples, batch_size):
    preprocess = VideoPreprocessor(training=False)
    videos, records = [], []
    for sample, frames in iter_clips(root, samples):
        clip = Video(torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous())
        videos.append(preprocess(clip))
        records.append(sample)
        if len(videos) == batch_size:
            yield torch.stack(videos), records
            videos, records = [], []
    if videos:
        yield torch.stack(videos), records
