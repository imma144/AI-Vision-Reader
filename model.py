
import torch
import torch.nn as nn


class ImmaPureCCTVNet(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.feats = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((3, 3))
        self.clf = nn.Sequential(
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.feats(x)
        x = self.pool(x)
        x = x.flatten(1)
        return self.clf(x)
