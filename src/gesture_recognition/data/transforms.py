import torch
from torchvision.transforms import v2


class VideoPreprocessor:
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, training=False):
        # Resize the shorter edge to 256 等比缩放到短边 256 像素
        operations = [v2.Resize(256, antialias=True)]

        # Train-only augmentation 仅训练集随机增强
        if training:
            jitter = v2.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.15,
                hue=0.02,
            )
            operations.extend([
                v2.RandomApply([v2.RandomRotation(5)], p=0.2),
                v2.RandomCrop((224, 224)),
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomApply([jitter], p=0.5),
                v2.RandomGrayscale(p=0.05),
            ])
        else:
            # Use a center crop for evaluation 评测时固定从中心裁剪
            operations.append(v2.CenterCrop((224, 224)))

        # Scale then normalize 像素先缩放到 0 到 1，再按通道归一化
        operations.extend([
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(self.MEAN, self.STD),
            v2.ToPureTensor(),
        ])
        self.transform = v2.Compose(operations)

    def __call__(self, video):
        # Share params across frames 同段各帧共用增强参数
        return self.transform(video)
