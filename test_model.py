
import sys
print("Testing model.py", file=sys.stderr)
from model import ImmaPureCCTVNet
import torch

print("Creating model...", file=sys.stderr)
model = ImmaPureCCTVNet(num_classes=7)
print("Model created!", file=sys.stderr)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total params: {total_params}", file=sys.stderr)
