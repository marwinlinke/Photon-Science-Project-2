import torch.nn as nn

class DANN(nn.Module):
    def __init__(self, depth: int = 16, out_dim: int = 256, grl_coef: float = 1.0):
        super().__init__()
        self.feature_extractor = FeatureExtractor(depth, out_dim)
        self.regressor = Regressor(out_dim)
        self.domain_classifier = DomainClassifier(out_dim, grl_coef=grl_coef)

    def forward(self, x):
        # inference path only: the domain classifier is not involved
        return self.regressor(self.feature_extractor(x))


CONFIG = dict(depth=16, out_dim=128)

def build():
    return DANN(**CONFIG)

class GRL(nn.Module):
    def __init__(self, coef: float = 0.1):
        super().__init__()
        self.coef = coef

    def set_lambda(self, coef: float):
        self.coef = coef

    def forward(self, x):
        return -self.coef * x + (1.0 + self.coef) * x.detach()


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2)
        )

    def forward(self, x):
        return self.conv(x)

class FeatureExtractor(nn.Module):
    def __init__(self, depth: int = 16, out_dim: int = 256, gap_size: int = 2):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(1, depth), # -> (16, 64, 64)
            ConvBlock(depth, depth * 2), # -> (32, 32, 32)
            ConvBlock(depth * 2, depth * 4), # -> (64, 16, 16)
            ConvBlock(depth * 4, depth * 8), # -> (128, 8, 8)
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((gap_size, gap_size)),
            nn.Flatten(),
            nn.Linear(depth * 8 * gap_size ** 2, out_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.head(self.features(x))

class Regressor(nn.Module):
    def __init__(self, in_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x):
        return self.head(x)

class DomainClassifier(nn.Module):
    def __init__(self, in_dim: int = 256, hidden_dim: int = 128, grl_coef: float = 0.1):
        super().__init__()
        self.grl = GRL(grl_coef)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(self.grl(x))