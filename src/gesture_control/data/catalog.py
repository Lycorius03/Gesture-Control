import csv
import shutil
from itertools import combinations
from pathlib import Path


class JesterCatalog:
    SPLITS = ("train", "validation", "test")

    # Label mapping and quotas 原始类别映射及各类配额
    GROUPS = (
        ("scroll_down", ("Swiping Up", "Sliding Two Fingers Up"), 600),
        ("scroll_up", ("Swiping Down", "Sliding Two Fingers Down"), 600),
        (
            "zoom_in",
            (
                "Zooming In With Two Fingers",
                "Zooming In With Full Hand",
                "Pulling Two Fingers In",
            ),
            400,
        ),
        (
            "zoom_out",
            (
                "Zooming Out With Two Fingers",
                "Zooming Out With Full Hand",
                "Pushing Two Fingers Away",
            ),
            400,
        ),
        ("no_gesture", ("No gesture",), 800),
        ("other", ("Doing other things",), 1200),
    )

    # Class order sets the IDs 类别按列表顺序编号
    TARGET_CLASSES = tuple(name for name, _, _ in GROUPS)

    @classmethod
    def check_subset_classes(cls, root):
        with (Path(root) / "labels/classes.csv").open(newline="", encoding="utf-8") as stream:
            classes = [(int(row["class_id"]), row["class_name"]) for row in csv.DictReader(stream)]
        if classes != list(enumerate(cls.TARGET_CLASSES)):
            raise ValueError("Subset class mapping differs from the shared six-class mapping")

    def __init__(self, directory):
        self.directory = Path(directory)
        self.classes = [row[0] for row in self.read("labels.csv")]
        if len(self.classes) != 27 or len(set(self.classes)) != 27:
            raise ValueError("Expected 27 unique original classes")

        # Unmapped classes use other 未单独映射的类别归入 other
        self.mapping = {label: "other" for label in self.classes}
        self.quotas = {label: 80 for label in self.classes}

        for target, labels, count in self.GROUPS:
            for label in labels:
                if label not in self.mapping:
                    raise ValueError(f"Unknown planned class: {label}")
                self.mapping[label], self.quotas[label] = target, count

        self.rows = {split: self.read(split + ".csv") for split in self.SPLITS}
        answers = self.read("test-answers.csv")
        test_ids = self.unique(self.rows["test"], 1)

        # Official test answers 测试标签取自官方答案
        self.rows["test"] = answers
        self.ids = {}
        for split, rows in self.rows.items():
            self.ids[split] = self.unique(rows, 2)
            if any(row[1] not in self.mapping for row in rows):
                raise ValueError(f"Unknown label in {split}")

        if test_ids != self.ids["test"]:
            raise ValueError("Test IDs and answer IDs differ")
        # Keep splits disjoint 同一视频不能出现在多个分区
        for split, other in combinations(self.SPLITS, 2):
            if self.ids[split] & self.ids[other]:
                raise ValueError(f"Official split overlap: {split}, {other}")

        if sum(self.quotas.values()) != 8000:
            raise ValueError("Invalid training quota")

    def read(self, name):
        with (self.directory / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.reader(stream, delimiter=";"))

    @staticmethod
    def unique(rows, width):
        if any(len(row) != width or not row[0].isdigit() for row in rows):
            raise ValueError("Invalid official CSV row")

        ids = {row[0] for row in rows}
        if len(ids) != len(rows):
            raise ValueError("Duplicate official video ID")

        return ids

    def quota(self, label, split):
        count = self.quotas[label]
        # One eighth for each eval split 验证集和测试集分别取训练配额的八分之一
        return count if split == "train" else count // 8

    def copy_original_labels(self, destination, selected):
        destination.mkdir(parents=True)
        shutil.copy2(self.directory / "labels.csv", destination / "labels.csv")

        # Preserve original CSV bytes 原样保留 CSV 和换行
        for name in ("train", "validation", "test", "test-answers"):
            split = "test" if name == "test-answers" else name
            lines = (self.directory / (name + ".csv")).read_bytes().splitlines(True)
            kept = [
                line
                for line in lines
                if line.split(b";")[0].strip().decode() in selected[split]
            ]
            if len(kept) != len(selected[split]):
                raise ValueError(f"Original label count mismatch: {name}")
            (destination / (name + ".csv")).write_bytes(b"".join(kept))
