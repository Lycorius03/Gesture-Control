import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.data.catalog import JesterCatalog
from gesture_control.data.loaders import JesterDataLoaders
from gesture_control.features import MobileNetFeatureExtractor
from gesture_control.training import Trainer, TrainingConfig
from gesture_control.training.runtime import Reproducibility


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

    loaders = JesterDataLoaders(config.data_root, config.batch_size, config.num_workers)
    # Select weights on validation 用验证集挑选权重
    trainer.fit(loaders.loader("train"), loaders.loader("validation"), args.resume)


if __name__ == "__main__":
    main()
