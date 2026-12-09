import sys
import unittest
from pathlib import Path

import torch
from torch import nn
from torchvision import tv_tensors
from torchvision.models import mobilenet_v3_small

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_recognition.data.transforms import VideoPreprocessor
from gesture_recognition.features import MobileNetFeatureExtractor


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.extractor = MobileNetFeatureExtractor(frame_batch_size=7)
        cls.video = torch.randn(2, 16, 3, 224, 224)

    def test_pretrained_output_and_frame_order(self):
        reference = mobilenet_v3_small(weights=self.extractor.WEIGHTS).eval()
        # Compare pooled features 以原模型的池化输出作对照
        reference.classifier = nn.Identity()

        with torch.no_grad():
            expected = reference(self.video.flatten(0, 1)).reshape(2, 16, 576)

        output = self.extractor(self.video)
        self.assertTrue(torch.isfinite(output).all())
        torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-4)

    def test_frozen_state_and_downstream_training(self):
        parent = nn.Sequential(
            self.extractor,
            nn.Flatten(1),
            nn.Linear(16 * 576, 6),
        )
        parent.train()
        self.assertTrue(all(not module.training for module in self.extractor.modules()))
        self.assertTrue(all(not p.requires_grad for p in self.extractor.parameters()))

        before = {key: value.clone() for key, value in self.extractor.state_dict().items()}
        video = self.video.clone().requires_grad_()
        features = self.extractor(video)
        self.assertFalse(features.requires_grad)
        parent[2](features.flatten(1)).square().mean().backward()

        self.assertIsNotNone(parent[2].weight.grad)
        self.assertIsNone(video.grad)
        self.assertTrue(all(p.grad is None for p in self.extractor.parameters()))

        for key, value in self.extractor.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))
        torch.testing.assert_close(features, self.extractor(video), rtol=0, atol=0)

    def test_preprocessing_and_cuda(self):
        frames = tv_tensors.Video(torch.randint(256, (16, 3, 240, 320), dtype=torch.uint8))
        video = VideoPreprocessor()(frames)
        cpu = self.extractor(video.unsqueeze(0))
        self.assertEqual(cpu.shape, (1, 16, 576))

        if torch.cuda.is_available():
            try:
                self.extractor.cuda()
                with torch.backends.cudnn.flags(allow_tf32=False):
                    gpu = self.extractor(video.unsqueeze(0).cuda())
                torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-4, rtol=1e-3)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mixed = self.extractor(video.unsqueeze(0).cuda())
                self.assertEqual(mixed.dtype, torch.float32)
                self.assertTrue(torch.isfinite(mixed).all())
            finally:
                self.extractor.cpu()

    def test_invalid_inputs(self):
        for size in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                MobileNetFeatureExtractor(frame_batch_size=size)

        for video in (self.video[0], self.video[:, :8], self.video[:, :, :1]):
            with self.assertRaises(ValueError):
                self.extractor(video)

        for video in (self.video[:0], self.video.to(torch.uint8)):
            with self.assertRaises(ValueError):
                self.extractor(video)


if __name__ == "__main__":
    unittest.main()
