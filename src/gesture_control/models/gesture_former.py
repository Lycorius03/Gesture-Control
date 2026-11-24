import torch
from torch import nn
from ..features import MobileNetFeatureExtractor

class AttentionPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.score_proj = nn.Linear(128, 1)

    def forward(self, H):
        score = self.score_proj(H)
        weights = torch.softmax(score, dim=1)
        pooled = torch.sum(H * weights, dim=1)
        return pooled

class GestureFormerClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_proj = nn.Linear(576, 128)

        self.feature_norm = nn.LayerNorm(128)
        
        self.pos_embed = nn.Parameter(torch.randn(1, 16, 128) * 0.02)
        
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=128, 
            nhead=4, 
            dim_feedforward=256, 
            dropout=0.1,
            activation='gelu', 
            batch_first=True,
            norm_first=True, 
        )
        self.encoder_layer.self_attn.dropout = 0.05
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer=self.encoder_layer,
            num_layers=2
        )
        
        self.attn_pool = AttentionPooling()
        
        self.classifier = nn.Linear(128, 6)

    def forward(self, x):
        x = self.feature_proj(x)
        x = self.feature_norm(x)
        x = x + self.pos_embed
        x = self.transformer(x)
        x = self.attn_pool(x)
        return self.classifier(x)

class GestureFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = MobileNetFeatureExtractor()
        self.classifierNet = GestureFormerClassifier()
    
    def forward(self, x):
        x = self.feature_extractor(x)
        return self.classifierNet(x)
