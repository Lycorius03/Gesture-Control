import csv
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .catalog import JesterCatalog
from .selection import SubsetSelector
from .verification import SubsetVerifier


class SubsetBuilder:
    def __init__(self, project):
        self.project = Path(project)
        self.source = self.project / "data" / "20bn-jester-v1"
        self.output = self.project / "data" / "jester_subset"
        self.catalog = JesterCatalog(self.project / "data" / "jester_labels")

    @staticmethod
    def csv(path, header, rows):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    def copy_clip(self, item):
        split, clip = item
        shutil.copytree(
            self.source / clip.video_id,
            self.output / split / clip.video_id,
        )

    def trim_clip(self, item):
        split, clip = item
        directory = self.output / split / clip.video_id
        kept = set(clip.sampled)
        for name in clip.frames:
            if name not in kept:
                (directory / name).unlink()

    def build(self):
        if self.output.exists():
            raise FileExistsError(f"Output already exists: {self.output}")

        selector = SubsetSelector(self.source, self.catalog)
        print("Step 1/4: selecting IDs and checking source frames", flush=True)
        clips = selector.select()

        # Record selected and rejected clips 记录入选和被剔除的视频
        self.output.mkdir()
        (self.output / "ids").mkdir()
        for split, items in clips.items():
            (self.output / "ids" / (split + ".txt")).write_text(
                "".join(clip.video_id + "\n" for clip in items), encoding="utf-8"
            )
        (self.output / "rejected.json").write_text(
            json.dumps(selector.rejected, indent=2), encoding="utf-8"
        )

        tasks = [(split, clip) for split, items in clips.items() for clip in items]
        # Check space before trimming 裁剪前需要存放完整副本
        required = sum(
            (self.source / clip.video_id / name).stat().st_size
            for _, clip in tasks
            for name in clip.frames
        )
        if shutil.disk_usage(self.output).free < required + 1024**3:
            raise OSError("Insufficient space to copy complete selected clips")

        print(f"Step 2/4: copying complete clips ({required} bytes)", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(self.copy_clip, tasks):
                pass

        print("Step 3/4: copying original label rows and writing CSV files", flush=True)
        labels = self.output / "labels"
        labels.mkdir()
        selected = {split: {c.video_id for c in items} for split, items in clips.items()}
        self.catalog.copy_original_labels(labels / "original", selected)

        # Shared class IDs 所有分区共用类别编号
        targets = self.catalog.TARGET_CLASSES
        self.csv(labels / "classes.csv", ("class_id", "class_name"), enumerate(targets))

        for split, items in clips.items():
            rows = []
            for clip in items:
                target = self.catalog.mapping[clip.label]
                rows.append((clip.video_id, clip.label, targets.index(target), target))
            self.csv(
                labels / (split + ".csv"),
                (
                    "video_id",
                    "original_label",
                    "class_id",
                    "class_name",
                ),
                rows,
            )

        # Record where each frame came from 记录每张采样帧的原始文件
        self.csv(
            self.output / "sampling.csv",
            (
                "split",
                "video_id",
                "original_frame_count",
                "sample_index",
                "filename",
                "sha256",
            ),
            (
                (split, c.video_id, len(c.frames), index, name, digest)
                for split, c in tasks
                for index, (name, digest) in enumerate(zip(c.sampled, c.hashes))
            ),
        )

        # Trim copies only 只裁剪副本帧
        print("Step 4/4: retaining 16 uniformly sampled frames per clip", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(self.trim_clip, tasks):
                pass

        print(
            "Verifying all output frames, labels, quotas and split boundaries",
            flush=True,
        )
        report = SubsetVerifier(self.source, self.output, self.catalog).verify(clips)

        report.update(
            seed=selector.seed,
            rejected_clips=len(selector.rejected),
            full_copy_bytes=required,
            sampling="numpy.linspace(0, N-1, 16, dtype=int)",
        )
        (self.output / "verification.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

        return report
