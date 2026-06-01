
import sys
print("1. Importing os...", file=sys.stderr)
import os
print("✓ os", file=sys.stderr)

print("2. Importing cv2...", file=sys.stderr)
import cv2
print("✓ cv2", file=sys.stderr)

print("3. Importing numpy...", file=sys.stderr)
import numpy as np
print("✓ numpy", file=sys.stderr)

print("4. Importing torch...", file=sys.stderr)
import torch
print("✓ torch", file=sys.stderr)

print("5. Importing torch.nn.functional...", file=sys.stderr)
import torch.nn.functional as F
print("✓ torch.nn.functional", file=sys.stderr)

print("6. Importing torchvision.transforms...", file=sys.stderr)
from torchvision import transforms
print("✓ torchvision.transforms", file=sys.stderr)

print("7. Importing PIL.Image...", file=sys.stderr)
from PIL import Image
print("✓ PIL.Image", file=sys.stderr)

print("8. Importing Flask...", file=sys.stderr)
from flask import Flask, request, render_template, jsonify
print("✓ Flask", file=sys.stderr)

print("9. Importing model...", file=sys.stderr)
from model import ImmaPureCCTVNet
print("✓ model imported!", file=sys.stderr)
print("10. Creating model instance...", file=sys.stderr)
model = ImmaPureCCTVNet(num_classes=7)
print("✓ model created!", file=sys.stderr)
print("✓ All imports okay!", file=sys.stderr)
