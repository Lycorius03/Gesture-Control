import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler
from torchvision import tv_tensors
from torchvision.transforms import v2

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.data.dataset import JesterDataset
from gesture_control.data.loaders import JesterDataLoaders
from gesture_control.data.transforms import VideoPreprocessor


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        (cls.root / "labels").mkdir()

        for split in ("train", "validation", "test"):
            with (cls.root / "labels" / f"{split}.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    (
                        "video_id",
                        "original_label",
                        "class_id",
                        "class_name",
                    ),
                )
                for video_id in ("1", "2", "3"):
                    writer.writerow((video_id, "Doing other things", 5, "other"))
                    directory = cls.root / split / video_id
                    directory.mkdir(parents=True)
                    for index in range(16, 0, -1):
                        Image.new("RGB", (320, 240), (index * 10,) * 3).save(
                            directory / f"{index}.jpg",
                        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_temporal_order_shape_dtype_and_label(self):
        video, label = JesterDataset(self.root, "validation")[0]
        self.assertEqual(video.shape, (16, 3, 224, 224))
        self.assertEqual(video.dtype, torch.float32)
        self.assertEqual(label, 5)

        values = torch.arange(1, 17).float() * 10 / 255
        expected = (values - VideoPreprocessor.MEAN[0]) / VideoPreprocessor.STD[0]
        # Pixel brightness marks frame order 用像素亮度标记帧顺序
        torch.testing.assert_close(video[:, 0, 100, 100], expected)

    def test_eval_is_deterministic(self):
        for split in ("validation", "test"):
            dataset = JesterDataset(self.root, split)
            torch.manual_seed(1)
            first, _ = dataset[0]
            torch.manual_seed(99)
            second, _ = dataset[0]

            self.assertTrue(torch.equal(first, second))

    def test_normalization(self):
        for value in (0, 255):
            video = tv_tensors.Video(torch.full((16, 3, 240, 320), value, dtype=torch.uint8))
            output = VideoPreprocessor()(video)
            expected = (
                value / 255 - torch.tensor(VideoPreprocessor.MEAN)
            ) / torch.tensor(
                VideoPreprocessor.STD,
            )
            torch.testing.assert_close(output[0, :, 0, 0], expected)
            self.assertTrue(torch.isfinite(output).all())

    def test_clip_augmentation_consistency(self):
        frame = torch.randint(0, 256, (1, 3, 240, 320), dtype=torch.uint8)
        video = tv_tensors.Video(frame.repeat(16, 1, 1, 1))
        preprocess = VideoPreprocessor(training=True)
        # Force random augmentation 测试时强制执行随机增强
        for operation in preprocess.transform.transforms:
            if isinstance(
                operation, (v2.RandomApply, v2.RandomHorizontalFlip, v2.RandomGrayscale)
            ):
                operation.p = 1.0

        for seed in (1, 2, 3):
            torch.manual_seed(seed)
            output = preprocess(video)
            self.assertTrue(torch.equal(output, output[:1].expand_as(output)))
            self.assertEqual(output.dtype, torch.float32)

        torch.manual_seed(4)
        self.assertFalse(torch.equal(output, preprocess(video)))

    def test_eval_resizes_short_side_and_center_crops(self):
        frame = torch.arange(320, dtype=torch.int64).remainder(256).to(torch.uint8)
        video = tv_tensors.Video(frame.expand(16, 3, 256, 320).clone())
        output = VideoPreprocessor()(video)
        expected = video.float()[:, :, 16:240, 48:272] / 255
        mean = torch.tensor(VideoPreprocessor.MEAN).view(1, 3, 1, 1)
        std = torch.tensor(VideoPreprocessor.STD).view(1, 3, 1, 1)
        torch.testing.assert_close(output, (expected - mean) / std)

    def test_sampler_and_partial_batch(self):
        loaders = JesterDataLoaders(self.root, batch_size=2)

        for split in ("train", "validation", "test"):
            loader = loaders.loader(split)
            kind = RandomSampler if split == "train" else SequentialSampler
            self.assertIsInstance(loader.sampler, kind)
            sizes = [len(labels) for _, labels in loader]
            self.assertEqual(sizes, [2, 1])
        self.assertEqual(JesterDataLoaders(self.root).loader("train").batch_size, 64)

    def test_windows_worker(self):
        loader = JesterDataLoaders(self.root, batch_size=2, num_workers=1).loader("test")
        images, labels = next(iter(loader))
        self.assertEqual(images.shape, (2, 16, 3, 224, 224))
        self.assertEqual(labels.tolist(), [5, 5])

    def test_source_bytes_unchanged(self):
        paths = list((self.root / "train" / "1").glob("*.jpg"))
        before = [hashlib.sha256(path.read_bytes()).digest() for path in paths]
        JesterDataset(self.root, "train")[0]
        self.assertEqual(before, [hashlib.sha256(path.read_bytes()).digest() for path in paths])

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            JesterDataset(self.root, "invalid")

    def test_incomplete_clip_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "labels").mkdir()
            (root / "labels" / "test.csv").write_text(
                "video_id,class_id\n1,5\n",
                encoding="utf-8",
            )
            (root / "test" / "1").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Expected 16 JPEG frames"):
                JesterDataset(root, "test")[0]


if __name__ == "__main__":
    unittest.main()
