"""The CNN classifiers, copied from the AIDE500 notebook (sections 6 and 15).

Net   = the Task 1 CNN (A0_baseline).
NetBN = the same CNN with BatchNorm (A6_BN, best validation accuracy).

build_model(name) lets the training script and the app pick one by name,
so the architecture can be stored as a simple string in MLflow.
"""

import torch.nn as nn
import torch.nn.functional as F

from tajweed.labels import NUM_CLASSES


class Net(nn.Module):
    """4 conv blocks + 2 fully connected layers. Input 3x64x64, output 8 scores."""

    def __init__(self, kernel_size=3, num_classes=NUM_CLASSES):
        super().__init__()
        p = kernel_size // 2  # padding that keeps the size
        self.conv1 = nn.Conv2d(3, 32, kernel_size, padding=p)     # -> 32x64x64 -> pool 32x32x32
        self.conv2 = nn.Conv2d(32, 64, kernel_size, padding=p)    # -> 64x32x32 -> pool 64x16x16
        self.conv3 = nn.Conv2d(64, 128, kernel_size, padding=p)   # -> 128x16x16 -> pool 128x8x8
        self.conv4 = nn.Conv2d(128, 256, kernel_size, padding=p)  # -> 256x8x8 -> avgpool 256x4x4
        self.pool = nn.MaxPool2d(2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.avgpool(F.relu(self.conv4(x)))
        x = x.view(-1, 256 * 4 * 4)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


class NetBN(nn.Module):
    """Same sizes as Net, with BatchNorm after every conv layer and after fc1."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # bias=False: the BatchNorm right after has its own bias
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool = nn.MaxPool2d(2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.bn_fc = nn.BatchNorm1d(512)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.avgpool(F.relu(self.bn4(self.conv4(x))))
        x = x.view(-1, 256 * 4 * 4)
        x = self.dropout(F.relu(self.bn_fc(self.fc1(x))))
        return self.fc2(x)


ARCHITECTURES = {
    "net": Net,
    "net_bn": NetBN,
}


def build_model(architecture: str) -> nn.Module:
    """Create an untrained CNN from its name ("net" or "net_bn")."""
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {architecture!r}, choose one of {list(ARCHITECTURES)}")
    return ARCHITECTURES[architecture]()
