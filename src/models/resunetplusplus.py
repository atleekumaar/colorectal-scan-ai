"""
ResUNet++ Architecture for Colorectal Polyp Semantic Segmentation.
Based on Jha et al., 'ResUNet++: An Advanced Architecture for Medical Image Segmentation'.
Target parameters: ~32.6M parameters.
Inputs: (B, 3, 256, 256) -> Outputs: (B, 1, 256, 256) raw logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block with reduction ratio 16."""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(x)
        return x * scale


class ResBlockSE(nn.Module):
    """Residual block with batch normalization, ReLU, and Squeeze-and-Excitation."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, reduction: int = 16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.se = SqueezeExcitation(out_channels, reduction=reduction)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.conv(x)
        out = self.se(out)
        out = self.relu(out + residual)
        return out


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling module."""
    def __init__(self, in_channels: int, out_channels: int, dilations=(1, 6, 12, 18)):
        super().__init__()
        self.aspp_blocks = nn.ModuleList()
        for d in dilations:
            if d == 1:
                conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            else:
                conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=d, dilation=d, bias=False)
            self.aspp_blocks.append(nn.Sequential(
                conv,
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
        # Image pooling branch
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(dilations) + 1), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = [block(x) for block in self.aspp_blocks]
        gp = self.global_pool(x)
        gp = F.interpolate(gp, size=x.shape[2:], mode='bilinear', align_corners=False)
        res.append(gp)
        cat = torch.cat(res, dim=1)
        return self.project(cat)


class AttentionBlock(nn.Module):
    """Attention Gate for decoder skip connections."""
    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int)
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=False)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class ResUNetPlusPlus(nn.Module):
    """
    ResUNet++ with Residual SE blocks, ASPP, and Attention skip connections.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Encoder Residual Blocks with SE
        self.enc1 = ResBlockSE(64, 128, stride=2, reduction=16)
        self.enc2 = ResBlockSE(128, 256, stride=2, reduction=16)
        self.enc3 = ResBlockSE(256, 512, stride=2, reduction=16)
        self.enc4 = ResBlockSE(512, 1024, stride=2, reduction=16)

        # Bottleneck ASPP
        self.aspp = ASPP(1024, 512)

        # Decoder Blocks with Attention
        self.att1 = AttentionBlock(f_g=512, f_l=512, f_int=256)
        self.up1 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec1 = ResBlockSE(1024, 512, reduction=16)

        self.att2 = AttentionBlock(f_g=256, f_l=256, f_int=128)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = ResBlockSE(512, 256, reduction=16)

        self.att3 = AttentionBlock(f_g=128, f_l=128, f_int=64)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = ResBlockSE(256, 128, reduction=16)

        self.att4 = AttentionBlock(f_g=64, f_l=64, f_int=32)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec4 = ResBlockSE(128, 64, reduction=16)

        # Output classifier
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        s0 = self.stem(x)         # (B, 64, 256, 256)
        e1 = self.enc1(s0)        # (B, 128, 128, 128)
        e2 = self.enc2(e1)        # (B, 256, 64, 64)
        e3 = self.enc3(e2)        # (B, 512, 32, 32)
        e4 = self.enc4(e3)        # (B, 1024, 16, 16)

        # Bottleneck
        b = self.aspp(e4)         # (B, 512, 16, 16)

        # Decoder 1
        u1 = self.up1(b)          # (B, 512, 32, 32)
        a1 = self.att1(g=u1, x=e3)# (B, 512, 32, 32)
        d1 = self.dec1(torch.cat([u1, a1], dim=1)) # (B, 512, 32, 32)

        # Decoder 2
        u2 = self.up2(d1)         # (B, 256, 64, 64)
        a2 = self.att2(g=u2, x=e2)# (B, 256, 64, 64)
        d2 = self.dec2(torch.cat([u2, a2], dim=1)) # (B, 256, 64, 64)

        # Decoder 3
        u3 = self.up3(d2)         # (B, 128, 128, 128)
        a3 = self.att3(g=u3, x=e1)# (B, 128, 128, 128)
        d3 = self.dec3(torch.cat([u3, a3], dim=1)) # (B, 128, 128, 128)

        # Decoder 4
        u4 = self.up4(d3)         # (B, 64, 256, 256)
        a4 = self.att4(g=u4, x=s0)# (B, 64, 256, 256)
        d4 = self.dec4(torch.cat([u4, a4], dim=1)) # (B, 64, 256, 256)

        logits = self.final_conv(d4) # (B, 1, 256, 256)
        return logits
