import torch
from torch import nn
from src.gesture_control.models.gesture_former import GestureFormer

device = torch.device("cuda")

model = GestureFormer().to(device)
model.eval()

x = torch.randn(1, 16, 3, 224, 224, device=device)

with torch.inference_mode():
    output = model(x)

print(f"Device: {output.device}")
print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")

from typing import cast

for layer in model.classifierNet.transformer.layers:
    attn = cast(nn.MultiheadAttention, layer.self_attn)
    print(attn.dropout)

