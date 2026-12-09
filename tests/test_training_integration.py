import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import tv_tensors

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_recognition.data.transforms import VideoPreprocessor
from gesture_recognition.features import MobileNetFeatureExtractor
from gesture_recognition.training import Trainer, TrainingConfig
from gesture_recognition.training.runtime import Reproducibility


class TrainingIntegrationTests(unittest.TestCase):
    def test_real_features_training_and_validation(self):
        torch.set_num_threads(2)
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with (
                self.subTest(device=device),
                tempfile.TemporaryDirectory() as temporary,
            ):
                config = TrainingConfig(output_dir=temporary, device=device, epochs=1)
                Reproducibility.setup(config.seed)
                frames = tv_tensors.Video(torch.randint(256, (16, 3, 240, 320), dtype=torch.uint8))
                video = VideoPreprocessor()(frames).unsqueeze(0)
                loader = DataLoader(TensorDataset(video, torch.tensor([2])), batch_size=1)
                extractor = MobileNetFeatureExtractor(frame_batch_size=8)
                before = {key: value.clone() for key, value in extractor.state_dict().items()}
                model = nn.Sequential(nn.Flatten(1), nn.Linear(16 * 576, 6))
                weights = model[1].weight.detach().clone()
                trainer = Trainer(config, model, extractor)
                # Train with real features 用实际提取的特征检验训练过程
                history = trainer.fit(loader, loader)
                result = trainer.run_epoch(loader, 1)

                self.assertEqual(len(history), 1)
                self.assertTrue(0 <= result["accuracy"] <= 1)
                self.assertFalse(torch.equal(weights, model[1].weight.detach().cpu()))
                self.assertFalse(extractor.training)
                self.assertTrue(all(parameter.grad is None for parameter in extractor.parameters()))
                for key, value in extractor.state_dict().items():
                    self.assertTrue(torch.equal(before[key], value.cpu()))
                if device == "cuda":
                    self.assertTrue(trainer.amp_enabled)
                    self.assertEqual(trainer.amp_dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
