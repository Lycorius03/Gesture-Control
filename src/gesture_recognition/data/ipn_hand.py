import csv
from collections import defaultdict

import cv2
import numpy as np


CLASSES = ("swipe_up", "swipe_down", "zoom_in", "zoom_out", "non_command")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def open_video(path):
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])


def sample_frames(start, end):
    # Use the Jester subset's endpoint-inclusive integer linspace.
    return np.linspace(0, end - start, 16, dtype=int) + start


def iter_clips(root, samples):
    by_video = defaultdict(list)
    for sample in samples:
        by_video[sample["video_path"]].append(sample)

    for path, segments in by_video.items():
        capture = open_video(root / path)
        next_frame = 1
        try:
            for sample in sorted(segments, key=lambda row: int(row["start_frame"])):
                start, end = int(sample["start_frame"]), int(sample["end_frame"])
                if start < next_frame:
                    raise ValueError(f"Overlapping intervals at {sample['sample_id']}")
                frames = []
                for number in sample_frames(start, end):
                    # Decode forward, converting only requested frames to RGB.
                    if number >= next_frame:
                        while next_frame <= number:
                            if not capture.grab():
                                raise OSError(f"Cannot decode frame {next_frame} in {path}")
                            next_frame += 1
                        ok, bgr = capture.retrieve()
                        if not ok:
                            raise OSError(f"Cannot retrieve frame {number} in {path}")
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames.append(rgb)
                yield sample, np.stack(frames)
        finally:
            capture.release()
