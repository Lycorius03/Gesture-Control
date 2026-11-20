import csv
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image


class SubsetVerifier:
    def __init__(self, source, output, catalog):
        self.source, self.output, self.catalog = source, output, catalog

    @staticmethod
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def check_clip(self, task):
        split, clip = task
        directory = self.output / split / clip.video_id
        names = sorted(p.name for p in directory.iterdir())

        # Recompute sample positions 根据原视频重算采样位置
        indices = np.linspace(0, len(clip.frames) - 1, 16, dtype=int)
        expected = [clip.frames[index] for index in indices]
        self.require(
            names == sorted(expected),
            f"Invalid sampled frames: {clip.video_id}",
        )

        source_names = sorted(p.name for p in (self.source / clip.video_id).iterdir())
        self.require(source_names == sorted(clip.frames), f"Source changed: {clip.video_id}")

        # Verify hashes and decoding 核对文件哈希，并确认可以解码
        for name, digest in zip(clip.sampled, clip.hashes):
            path = directory / name
            self.require(
                hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                f"Copied bytes differ: {clip.video_id}/{name}",
            )
            with Image.open(path) as image:
                image.load()

    def verify(self, clips):
        report = {"passed": True, "splits": {}, "total_clips": 0, "total_frames": 0}
        seen = set()
        targets = self.catalog.TARGET_CLASSES

        for split, items in clips.items():
            ids = {clip.video_id for clip in items}
            self.require(len(ids) == len(items) and not seen & ids, "Duplicate subset ID")
            seen.update(ids)
            self.require(ids <= self.catalog.ids[split], f"Split leakage: {split}")

            manifest = self.output / "ids" / f"{split}.txt"
            self.require(
                set(manifest.read_text().splitlines()) == ids,
                f"ID manifest mismatch: {split}",
            )
            directories = {p.name for p in (self.output / split).iterdir()}
            self.require(directories == ids, f"Unexpected output directories: {split}")

            # Check quotas for source classes 按原始类别核对采样数量
            original = Counter(c.label for c in items)
            expected = {label: self.catalog.quota(label, split) for label in self.catalog.classes}
            self.require(dict(original) == expected, f"Quota mismatch: {split}")

            official = dict(self.catalog.rows[split])
            self.require(
                all(official[c.video_id] == c.label for c in items),
                f"Official label mismatch: {split}",
            )

            with (self.output / "labels" / (split + ".csv")).open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            wanted = []
            for clip in items:
                target = self.catalog.mapping[clip.label]
                class_id = str(targets.index(target))
                wanted.append((clip.video_id, clip.label, class_id, target))
            self.require(
                [tuple(row.values()) for row in rows] == wanted,
                f"Mapped labels mismatch: {split}",
            )

            report["splits"][split] = {
                "clips": len(items),
                "frames": len(items) * 16,
                "original_classes": dict(original),
                "target_classes": dict(Counter(self.catalog.mapping[c.label] for c in items)),
            }
            report["total_clips"] += len(items)
            report["total_frames"] += len(items) * 16

        # Verify original CSV bytes 逐字节核对官方标签
        for name in ("labels", "train", "validation", "test", "test-answers"):
            source = (self.catalog.directory / (name + ".csv")).read_bytes()
            if name != "labels":
                split = "test" if name == "test-answers" else name
                selected = {c.video_id for c in clips[split]}
                source = b"".join(
                    line
                    for line in source.splitlines(True)
                    if line.split(b";")[0].strip().decode() in selected
                )
            self.require(
                (self.output / "labels" / "original" / (name + ".csv")).read_bytes() == source,
                f"Original label bytes differ: {name}",
            )

        # Check the sampled-frame list 核对采样清单中的帧和哈希
        with (self.output / "sampling.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        wanted = [
            (split, c.video_id, str(len(c.frames)), str(i), name, digest)
            for split, items in clips.items()
            for c in items
            for i, (name, digest) in enumerate(zip(c.sampled, c.hashes))
        ]
        self.require([tuple(row.values()) for row in rows] == wanted, "Sampling record mismatch")
        self.require(report["total_clips"] == 10000, "Expected 10000 clips")

        tasks = [(split, c) for split, items in clips.items() for c in items]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(self.check_clip, tasks):
                pass

        report["checks"] = [
            "official_split_membership",
            "pairwise_disjoint_ids",
            "original_and_target_quotas",
            "original_label_bytes",
            "mapped_labels",
            "sampling_manifest",
            "16_uniform_frames",
            "first_and_last_frames",
            "jpeg_decode",
            "sha256_copy_integrity",
            "source_frame_inventory_unchanged",
        ]

        return report
