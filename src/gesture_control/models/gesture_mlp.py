import torch
from torch import nn
from ..features import MobileNetFeatureExtractor

class MLPClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(576, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Flatten(start_dim=1),
            nn.Linear(2048, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        return self.mlp(x)

class GestureMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = MobileNetFeatureExtractor()
        self.classifier =  MLPClassifier()
    
    def forward(self, x):
        x = self.feature_extractor(x)
        return self.classifier(x)