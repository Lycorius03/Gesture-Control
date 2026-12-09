import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms.v2.functional import pil_to_tensor

from .catalog import JesterCatalog
from .transforms import VideoPreprocessor


class JesterDataset(Dataset):
    def __init__(self, root, split):
        if split not in JesterCatalog.SPLITS:
            raise ValueError(f"Unknown split: {split}")

        self.root, self.split = Path(root), split
        with (self.root / "labels" / f"{split}.csv").open(
            newline="",
            encoding="utf-8",
        ) as stream:
            self.samples = list(csv.DictReader(stream))

        if not self.samples:
            raise ValueError(f"Empty split: {split}")

        ids = [row["video_id"] for row in self.samples]
        if len(ids) != len(set(ids)) or any(not value.isdigit() for value in ids):
            raise ValueError(f"Invalid or duplicate video IDs: {split}")
        if any(not 0 <= int(row["class_id"]) < 6 for row in self.samples):
            raise ValueError(f"Invalid class ID: {split}")

        self.preprocess = VideoPreprocessor(training=split == "train")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        directory = self.root / self.split / sample["video_id"]

        # Sort frame IDs numerically 按数字帧号恢复时序
        paths = sorted(directory.glob("*.jpg"), key=lambda path: int(path.stem))
        if len(paths) != 16:
            raise ValueError(f"Expected 16 JPEG frames: {directory}")

        # Decode JPEGs as RGB 将 JPEG 解码为 RGB 张量
        frames = []
        for path in paths:
            with Image.open(path) as image:
                frames.append(pil_to_tensor(image.convert("RGB")))

        # Stack frames as [T, C, H, W] 沿时间轴堆叠所有帧
        video = tv_tensors.Video(torch.stack(frames))
        return self.preprocess(video), int(sample["class_id"])


def jester_loader(root, split, batch_size=64, num_workers=0):
    return DataLoader(
        JesterDataset(root, split),
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=num_workers,
    )
