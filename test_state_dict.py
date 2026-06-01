
import sys
print("Starting...", file=sys.stderr)
import torch
from model import ImmaPureCCTVNet

print("Model imported!", file=sys.stderr)
model = ImmaPureCCTVNet(num_classes=7)
print("Model created!", file=sys.stderr)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total params: {total_params:,}", file=sys.stderr)

print("Loading state dict...", file=sys.stderr)
state_dict = torch.load("imma_pure_model.pt", map_location="cpu")
print(f"State dict loaded! Keys: {list(state_dict.keys())}", file=sys.stderr)

model.load_state_dict(state_dict, strict=False)
print("State dict loaded successfully!", file=sys.stderr)
model.eval()
print("Model ready!", file=sys.stderr)
