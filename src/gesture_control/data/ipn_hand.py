import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from gesture_control.training.experiment import ExperimentLog


EXPECTED_SEGMENTS = 5649
LABEL_MAP = {
    "G03": "swipe_up",
    "G04": "swipe_down",
    "G10": "zoom_in",
    "G11": "zoom_out",
}
CLASSES = (*LABEL_MAP.values(), "non_command")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def open_video(path):
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])


def scan_video(path):
    capture = open_video(path)
    try:
        header_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        decoded_frames = 0
        while capture.grab():
            decoded_frames += 1
    finally:
        capture.release()
    return header_frames, decoded_frames, width, height, fps


def build_manifest(root, destination):
    annotation_path, = root.rglob("Annot_List.txt")
    annotation_dir = annotation_path.parent
    annotations = read_csv(annotation_path)
    metadata = {row["Video Name"]: row for row in read_csv(annotation_dir / "metadata.csv")}
    label_ids = {row["label"]: int(row["id"]) for row in read_csv(annotation_dir / "classIdx.txt")}

    videos = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".avi", ".mp4") or not path.is_file():
            continue
        if path.stem in videos:
            raise ValueError(f"Multiple files for IPN Hand video {path.stem}")
        videos[path.stem] = path

    annotated_ids = sorted({row["video"] for row in annotations})
    available_ids = [video_id for video_id in annotated_ids if video_id in videos]
    with ThreadPoolExecutor(max_workers=8) as workers:
        scanned = workers.map(scan_video, (videos[video_id] for video_id in available_ids))
        progress = tqdm(scanned, total=len(available_ids), desc="Scan videos", mininterval=5)
        scans = dict(zip(available_ids, progress))

    video_audit = {}
    for video_id in sorted(set(annotated_ids) | videos.keys()):
        header, decoded, width, height, fps = scans.get(video_id, (None,) * 5)
        video_audit[video_id] = {
            "video_id": video_id,
            "video_path": videos[video_id].relative_to(root).as_posix() if video_id in videos else "",
            "official_split": metadata.get(video_id, {}).get("Set"),
            "registered_frames": metadata.get(video_id, {}).get("Frames"),
            "header_frames": header,
            "decoded_frames": decoded,
            "width": width,
            "height": height,
            "fps": fps,
        }

    manifest = []
    sample_ids = set()
    for row in annotations:
        video_id, label = row["video"], row["label"]
        label_id, start, end, length = (int(row[k]) for k in ("id", "t_start", "t_end", "frames"))
        sample_id = f"{video_id}:{start}-{end}"
        if sample_id in sample_ids or label_ids.get(label) != label_id:
            raise ValueError(f"Duplicate segment or invalid label ID in {sample_id}")
        video = video_audit[video_id]
        if not 1 <= start <= end <= int(video["registered_frames"]) or length != end - start + 1:
            raise ValueError(f"Invalid annotated interval in {sample_id}")
        sample_ids.add(sample_id)

        reason = ""
        if not video["video_path"]:
            reason = "missing_video"
        elif video["decoded_frames"] == 0:
            reason = "video_has_no_decodable_frames"
        elif end > video["decoded_frames"]:
            reason = "annotated_end_exceeds_decoded_frames"

        manifest.append({
            "sample_id": sample_id,
            "video_id": video_id,
            "video_path": video["video_path"],
            "official_split": video["official_split"],
            "start_frame": start,
            "end_frame": end,
            "segment_frames": length,
            "original_label": label,
            "original_label_id": label_id,
            "mapped_label": LABEL_MAP.get(label, "non_command"),
            "decoded_video_frames": video["decoded_frames"],
            "status": "excluded" if reason else "available",
            "reason": reason,
        })

    destination.mkdir(parents=True, exist_ok=False)
    log = ExperimentLog(destination)
    log.write_csv("video_audit.csv", list(video_audit.values()))
    log.write_csv("manifest.csv", manifest)
    return manifest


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
