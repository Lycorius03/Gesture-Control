import torch
from torch import nn
from src.gesture_control.models.gesture_mlp import GestureMLP

device = torch.device("cuda")

model = GestureMLP().to(device)
model.eval()

x = torch.randn(1, 16, 3, 224, 224, device=device)

with torch.inference_mode():
    output = model(x)

print(f"Device: {output.device}")
print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")


