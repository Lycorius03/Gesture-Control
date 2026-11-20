import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.data.transforms import VideoPreprocessor
from gesture_control.features import MobileNetFeatureExtractor
from gesture_control.inference import camera_predictions, load_clip_model
from gesture_control.training.config import TrainingConfig


class RecordingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []
        self.modes = []

    def forward(self, batch):
        self.inputs.append(batch.cpu())
        self.modes.append((self.training, torch.is_inference_mode_enabled()))
        return torch.arange(6, dtype=torch.float32, device=batch.device).unsqueeze(0)


class CameraInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)

    @staticmethod
    def simulated_frames(count):
        # Red encodes frame order; blue and green expose channel swaps.
        return [np.full((24, 32, 3), (210, 120, i), dtype=np.uint8) for i in range(count)]

    @patch("gesture_control.inference.cv2.VideoCapture")
    def test_unfilled_window_does_not_run_model(self, capture):
        model = RecordingModel()
        camera = capture.return_value
        for count in (15, 30):
            with self.subTest(count=count):
                frames = self.simulated_frames(count)
                camera.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
                self.assertEqual(list(camera_predictions(model, window_frames=31)), [])
                self.assertEqual(model.inputs, [])
        self.assertEqual(camera.release.call_count, 2)

    @patch("gesture_control.inference.monotonic", side_effect=range(32))
    @patch("gesture_control.inference.cv2.VideoCapture")
    def test_slides_and_samples_frames_in_order(self, capture, _clock):
        frames = self.simulated_frames(32)
        camera = capture.return_value
        camera.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
        model = RecordingModel()

        results = list(camera_predictions(model, camera_index=2, window_frames=31))

        capture.assert_called_once_with(2)
        camera.release.assert_called_once_with()
        self.assertEqual([timestamp for timestamp, _, _ in results], [30, 31])
        self.assertEqual(model.modes, [(False, True), (False, True)])

        mean = torch.tensor(VideoPreprocessor.MEAN)
        std = torch.tensor(VideoPreprocessor.STD)
        for start, batch in enumerate(model.inputs):
            self.assertEqual(batch.shape, (1, 16, 3, 224, 224))
            self.assertEqual(batch.dtype, torch.float32)
            rgb = torch.tensor([[i, 120, 210] for i in range(start, start + 31, 2)])
            torch.testing.assert_close(batch[0, :, :, 112, 112], (rgb / 255 - mean) / std)

        expected_logits = torch.arange(6, dtype=torch.float32).unsqueeze(0)
        for _, logits, probabilities in results:
            torch.testing.assert_close(logits.cpu(), expected_logits)
            torch.testing.assert_close(probabilities.cpu(), expected_logits.softmax(dim=-1))

    @patch("gesture_control.inference.cv2.VideoCapture")
    def test_both_checkpoint_models_with_simulated_frames(self, capture):
        extractor = MobileNetFeatureExtractor(pretrained=False)
        frames = self.simulated_frames(16)
        camera = capture.return_value
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "model.pth"
            for filename in ("train.yaml", "train_former.yaml"):
                with self.subTest(config=filename):
                    config = TrainingConfig.load(PROJECT / "configs" / filename, PROJECT)
                    torch.save({
                        "config": config.to_dict(),
                        "extractor": extractor.state_dict(),
                        "model": config.build_model().state_dict(),
                    }, checkpoint)
                    model = load_clip_model(checkpoint)
                    camera.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]

                    (_, logits, probabilities), = list(camera_predictions(model, window_frames=16))

                    self.assertEqual(logits.shape, (1, 6))
                    self.assertTrue(torch.isfinite(logits).all())
                    torch.testing.assert_close(probabilities, logits.softmax(dim=-1))


if __name__ == "__main__":
    unittest.main()
