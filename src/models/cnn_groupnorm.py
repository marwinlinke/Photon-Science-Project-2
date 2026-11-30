"""Small CNN with GroupNorm (formerly the network inside models/dann.py, now a normal base model).

    image (1, 128, 128)
    4 x [Conv 3x3 -> GroupNorm(8) -> ReLU -> MaxPool 2]   16 -> 32 -> 64 -> 128 channels, 8 x 8
    AdaptiveAvgPool 2x2 -> Flatten -> Linear (512 -> 128) -> ReLU      = features(x)
    head: Linear (128 -> 128) -> ReLU -> Linear (128 -> 3)             -> X, Y, Z

GroupNorm instead of BatchNorm: the statistics are computed per image, so they do not depend on what else
is in the batch (no AdaBN effect). For domain adaptation: python src/train.py ... --model cnn_groupnorm --dann
"""
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        return self.conv(x)


class CNNGroupNorm(nn.Module):
    def __init__(self, depth=16, out_dim=128, hidden=128, gap_size=2):
        super().__init__()
        self.body = nn.Sequential(                       # feature extractor
            ConvBlock(1, depth),                         # -> (16, 64, 64)
            ConvBlock(depth, depth * 2),                 # -> (32, 32, 32)
            ConvBlock(depth * 2, depth * 4),             # -> (64, 16, 16)
            ConvBlock(depth * 4, depth * 8),             # -> (128, 8, 8)
            nn.AdaptiveAvgPool2d((gap_size, gap_size)),
            nn.Flatten(),
            nn.Linear(depth * 8 * gap_size ** 2, out_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(                       # regressor
            nn.Linear(out_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 3),
        )

    def features(self, x):
        """(B, 1, H, W) -> (B, out_dim): output of the feature extractor."""
        return self.body(x)

    def forward(self, x):
        return self.head(self.features(x))


# sizes used by train.py (--model cnn_groupnorm); logged in each run's config.json
CONFIG = dict(depth=16, out_dim=128, hidden=128, gap_size=2)


def build():
    return CNNGroupNorm(**CONFIG)
