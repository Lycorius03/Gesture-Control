import hashlib
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Clip:
    video_id: str
    label: str
    frames: list[str]
    sampled: list[str]
    hashes: list[str]


class SubsetSelector:
    def __init__(self, source, catalog, seed=42):
        self.source = Path(source)
        self.catalog = catalog
        self.seed = seed
        self.rejected = []

    def inspect(self, row):
        video_id, label = row
        directory = self.source / video_id

        try:
            entries = list(directory.iterdir())
            if any(not p.is_file() or p.suffix.lower() != ".jpg" for p in entries):
                raise ValueError("Unexpected video directory entry")

            frames = sorted(entries, key=lambda path: int(path.stem))
            if len(frames) < 16:
                raise ValueError("Fewer than 16 frames")

            # Require consecutive frame numbers 帧号必须从 1 开始连续
            numbers = [int(path.stem) for path in frames]
            if numbers != list(range(1, len(frames) + 1)):
                raise ValueError("Missing or duplicate frame number")

            # Decode all frames 逐帧排除损坏视频
            for path in frames:
                with Image.open(path) as image:
                    if image.format != "JPEG":
                        raise ValueError("Non-JPEG frame")
                    image.load()

            # Sample evenly, including endpoints 等距取整，保留首帧和末帧
            indices = np.linspace(0, len(frames) - 1, 16, dtype=int)
            # Find the selected JPEGs 按采样位置找到对应的 JPEG 文件
            sampled = [frames[index] for index in indices]
            # Hash before copying 复制前记录原始帧哈希
            hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sampled]

            clip = Clip(
                video_id,
                label,
                [p.name for p in frames],
                [p.name for p in sampled],
                hashes,
            )
            return clip, None
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            return None, {"video_id": video_id, "label": label, "reason": str(error)}

    def select(self):
        result = {}
        rng = random.Random(self.seed)

        with ThreadPoolExecutor(max_workers=8) as pool:
            for split in self.catalog.SPLITS:
                clips = []
                for label in self.catalog.classes:
                    candidates = [row for row in self.catalog.rows[split] if row[1] == label]
                    rng.shuffle(candidates)
                    needed = self.catalog.quota(label, split)
                    accepted, offset = [], 0

                    # Replace in the same group 从同一类别和分区补足配额
                    while len(accepted) < needed:
                        batch = candidates[offset : offset + needed - len(accepted)]
                        if not batch:
                            raise ValueError(f"Insufficient valid clips: {split}/{label}")

                        offset += len(batch)
                        for clip, rejection in pool.map(self.inspect, batch):
                            if clip is not None:
                                accepted.append(clip)
                            else:
                                self.rejected.append({"split": split, **rejection})

                    clips.extend(accepted)
                    print(f"Selected {split}: {label} = {needed}", flush=True)

                result[split] = clips

        return result
