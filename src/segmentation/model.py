"""Residual U-Net architecture for StarDist 2D nuclei instance segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import N_RAYS


class ResConvBlock(nn.Module):
    """Two 3x3 Conv-BN-ReLU layers with a residual skip connection."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class StarDistUNet(nn.Module):
    """StarDist-inspired 2D Residual U-Net with dual heads:
      - `prob_logits`: (B, 1, H, W) object center probability logits (apply sigmoid at inference)
      - `dist`:        (B, n_rays, H, W) non-negative star-convex radial distances in pixels
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_rays: int = N_RAYS,
        base_channels: int = 32,
        head_channels: int = 128,
    ) -> None:
        super().__init__()
        c1 = base_channels          # 32
        c2 = base_channels * 2      # 64
        c3 = base_channels * 4      # 128
        c4 = base_channels * 8      # 256
        c5 = base_channels * 16     # 512

        # Encoder
        self.enc1 = ResConvBlock(in_channels, c1)
        self.enc2 = ResConvBlock(c1, c2)
        self.enc3 = ResConvBlock(c2, c3)
        self.enc4 = ResConvBlock(c3, c4)
        self.bottleneck = ResConvBlock(c4, c5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Decoder (bilinear upsampling avoids checkerboard artifacts in distance maps)
        self.dec4 = ResConvBlock(c5 + c4, c4)
        self.dec3 = ResConvBlock(c4 + c3, c3)
        self.dec2 = ResConvBlock(c3 + c2, c2)
        self.dec1 = ResConvBlock(c2 + c1, c1)

        # Shared feature refinement before dual StarDist heads
        self.feat_head = nn.Sequential(
            nn.Conv2d(c1, head_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        self.prob_head = nn.Conv2d(head_channels, 1, kernel_size=1)
        self.dist_head = nn.Conv2d(head_channels, n_rays, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, scale_factor=2, mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))

        feat = self.feat_head(d1)
        prob_logits = self.prob_head(feat)
        dist = F.softplus(self.dist_head(feat))
        return prob_logits, dist
