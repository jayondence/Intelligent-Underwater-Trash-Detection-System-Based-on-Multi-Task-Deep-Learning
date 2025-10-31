"""Tiny backbone module"""

import torch.nn as nn


class TinyBackbone(nn.Module):
    def __init__(self, in_channels=3, features=16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, features, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(features)  # 第一层也加归一化
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(features, features, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(features)  # 第二层归一化

    def forward(self, x):
        x = self.relu(self.norm1(self.conv1(x)))  # Conv → BN → ReLU
        x = self.relu(self.norm2(self.conv2(x)))  # Conv → BN → ReLU
        return x