
import sys
print("Starting...", file=sys.stderr)
import torch
from model import ImmaPureCCTVNet

print("Model imported!", file=sys.stderr)
model = ImmaPureCCTVNet(num_classes=7)
print("Model created!", file=sys.stderr)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total params: {total_params:,}", file=sys.stderr)

if __file__ == "__main__":
    pass
