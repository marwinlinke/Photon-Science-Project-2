import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class PretrainedResNet18(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Linear(feat_dim, 3)

    def features(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        f = self.backbone(x)
        return torch.flatten(f, 1)

    def forward(self, x):
        return self.head(self.features(x))


CONFIG = dict(pretrained=True)


def build():
    return PretrainedResNet18(**CONFIG)