"""ResNet18 encoder + U-Net decoder for the pretrained-encoder pilot."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


def conv_bn_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class ResNet18UNet(nn.Module):
    def __init__(self, pretrained_path: str | None = None, freeze_encoder: bool = True):
        super().__init__()
        backbone = resnet18(weights=None)
        if pretrained_path:
            state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            backbone.load_state_dict(state)

        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.dec4 = conv_bn_relu(512 + 256, 256)
        self.dec3 = conv_bn_relu(256 + 128, 128)
        self.dec2 = conv_bn_relu(128 + 64, 64)
        self.dec1 = conv_bn_relu(64, 32)
        self.head = nn.Conv2d(32, 1, 1)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if freeze_encoder:
            for module in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
                for parameter in module.parameters():
                    parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        stem = self.stem(x)
        c1 = self.layer1(stem)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        u = F.interpolate(c4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        u = self.dec4(torch.cat([u, c3], dim=1))
        u = F.interpolate(u, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        u = self.dec3(torch.cat([u, c2], dim=1))
        u = F.interpolate(u, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        u = self.dec2(torch.cat([u, c1], dim=1))
        u = F.interpolate(u, size=x.shape[-2:], mode="bilinear", align_corners=False)
        u = self.dec1(u)
        return self.head(u)
