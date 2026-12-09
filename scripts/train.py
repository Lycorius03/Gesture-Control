import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_recognition.data.catalog import JesterCatalog
from gesture_recognition.data.dataset import jester_loader
from gesture_recognition.features import MobileNetFeatureExtractor
from gesture_recognition.training import Trainer, TrainingConfig
from gesture_recognition.training.runtime import Reproducibility


def main():
    parser = argparse.ArgumentParser(description="Train or resume a gesture classifier")
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/train.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = TrainingConfig.load(args.config, PROJECT)
    JesterCatalog.check_subset_classes(config.data_root)

    # Set the model seed 固定模型权重初始化的随机种子
    Reproducibility.setup(config.seed)
    model = config.build_model()
    extractor = MobileNetFeatureExtractor(config.frame_batch_size, pretrained=not args.resume)
    trainer = Trainer(config, model, extractor)

    train_loader, validation_loader = (
        jester_loader(config.data_root, split, config.batch_size, config.num_workers)
        for split in ("train", "validation")
    )
    # Select weights on validation 用验证集挑选权重
    trainer.fit(train_loader, validation_loader, args.resume)


if __name__ == "__main__":
    main()
