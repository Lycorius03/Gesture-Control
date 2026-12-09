import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class MobileNetFeatureExtractor(nn.Module):
    FEATURE_DIM = 576
    WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1

    def __init__(self, frame_batch_size=64, *, pretrained=True):
        super().__init__()

        if not isinstance(frame_batch_size, int) or frame_batch_size < 1:
            raise ValueError("frame_batch_size must be a positive integer")

        model = mobilenet_v3_small(weights=self.WEIGHTS if pretrained else None)

        # One 576-D vector per frame 每帧得到一个 576 维特征向量
        self.backbone = nn.Sequential(
            model.features,
            model.avgpool,
            nn.Flatten(1),
        )

        self.frame_batch_size = frame_batch_size
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Freeze BatchNorm statistics 训练时保持 BatchNorm 的统计量固定
        return super().train(False)

    @torch.no_grad()
    def encode(self, frames):
        if frames.ndim != 4 or frames.shape[1:] != (3, 224, 224):
            raise ValueError("Expected frames shape (N, 3, 224, 224)")
        if frames.shape[0] == 0 or frames.dtype != torch.float32:
            raise ValueError("Expected a nonempty FP32 preprocessed frame batch")

        chunks = frames.split(self.frame_batch_size)
        return torch.cat([self.backbone(chunk).float() for chunk in chunks])

    @torch.no_grad()
    def forward(self, video):
        if video.shape[1:] != (16, 3, 224, 224):
            raise ValueError("Expected video shape (B, 16, 3, 224, 224)")
        if video.shape[0] == 0 or video.dtype != torch.float32:
            raise ValueError("Expected a nonempty FP32 preprocessed video batch")

        # Batch frames in order 合并批次轴和时间轴，再按顺序分块
        features = self.encode(video.flatten(0, 1))

        # Restore shape [B, T, D] 恢复批次、帧数和特征维度
        return features.reshape(video.shape[0], 16, self.FEATURE_DIM)
