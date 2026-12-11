"""Small mobile-friendly ResNet-style CNN for 64x64 single-channel input.

~1.3M params with default widths. Only Conv/BN/ReLU/Add/GlobalAvgPool/Linear ops,
so it converts cleanly to Core ML (mlprogram) and ONNX (opset 13+).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.act(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        s = x if self.short is None else self.short(x)
        return self.act(y + s)


class GujHWNet(nn.Module):
    def __init__(self, num_classes: int, widths=(32, 64, 128, 192), dropout: float = 0.2):
        super().__init__()
        w0, w1, w2, w3 = widths
        self.stem = nn.Sequential(nn.Conv2d(1, w0, 3, 1, 1, bias=False), nn.BatchNorm2d(w0), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            Block(w0, w0, 2),   # 32x32
            Block(w0, w1, 2),   # 16x16
            Block(w1, w1),
            Block(w1, w2, 2),   # 8x8
            Block(w2, w2),
            Block(w2, w3, 2),   # 4x4
            Block(w3, w3),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(w3, num_classes)

    def forward(self, x):
        x = self.features(self.stem(x))
        x = torch.flatten(self.pool(x), 1)
        return self.fc(self.drop(x))


def build_model(num_classes: int, arch: str = "base") -> GujHWNet:
    widths = {"small": (24, 48, 96, 160), "base": (32, 64, 128, 192), "large": (48, 96, 160, 256)}[arch]
    return GujHWNet(num_classes, widths)


def count_params(m) -> int:
    return sum(p.numel() for p in m.parameters())
