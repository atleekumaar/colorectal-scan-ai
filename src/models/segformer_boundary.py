"""
Phase 2 Architectural Novelty: Boundary-Refined SegFormer-B2 (SegFormerB2Boundary).
Enhances SegFormer-B2 with a lightweight Uncertainty-Guided Edge/Boundary Refinement Head
fusing high-resolution Stage-1/Stage-2 encoder features with coarse decoder logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerConfig


class BoundaryRefinementHead(nn.Module):
    """
    Lightweight residual boundary-refinement module guided by coarse boundary uncertainty:
    attention = 1 - |2 * sigmoid(coarse_logits) - 1| (peaks at p=0.5 edges).
    """
    def __init__(self, c1_channels: int = 64, c2_channels: int = 128, mid_channels: int = 48):
        super().__init__()
        self.proj1 = nn.Sequential(
            nn.Conv2d(c1_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        self.proj2 = nn.Sequential(
            nn.Conv2d(c2_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        self.refine_conv = nn.Sequential(
            nn.Conv2d(mid_channels * 2 + 1, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, kernel_size=1)
        )

    def forward(
        self,
        feat1: torch.Tensor,
        feat2: torch.Tensor,
        coarse_logits: torch.Tensor
    ) -> torch.Tensor:
        target_size = coarse_logits.shape[2:]
        p1 = F.interpolate(self.proj1(feat1), size=target_size, mode="bilinear", align_corners=False)
        p2 = F.interpolate(self.proj2(feat2), size=target_size, mode="bilinear", align_corners=False)

        coarse_prob = torch.sigmoid(coarse_logits)
        # Boundary uncertainty attention: 1.0 near p=0.5, 0.0 in confident interior/background
        boundary_attn = 1.0 - torch.abs(2.0 * coarse_prob - 1.0)

        fused = torch.cat([p1 * (1.0 + boundary_attn), p2, coarse_prob], dim=1)
        delta = self.refine_conv(fused)
        return coarse_logits + delta


class SegFormerB2Boundary(nn.Module):
    """
    SegFormer-B2 with Uncertainty-Guided Boundary Refinement Head.
    Drop-in compatible with (B, 3, H, W) -> (B, 1, H, W) raw logits.
    """
    def __init__(self, pretrained: bool = True, num_classes: int = 1):
        super().__init__()
        self.num_classes = num_classes
        backbone_id = "nvidia/mit-b2"

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                backbone_id,
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
        else:
            config = SegformerConfig.from_pretrained(backbone_id, num_labels=num_classes)
            self.model = SegformerForSemanticSegmentation(config)

        # mit-b2 encoder hidden dims: [64, 128, 320, 512]
        self.boundary_head = BoundaryRefinementHead(c1_channels=64, c2_channels=128, mid_channels=48)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        outputs = self.model(pixel_values=x, output_hidden_states=True)
        coarse_logits = F.interpolate(
            outputs.logits,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )
        hidden_states = outputs.hidden_states
        # Stage 1 and Stage 2 encoder feature maps
        feat1 = hidden_states[0]
        feat2 = hidden_states[1]
        refined_logits = self.boundary_head(feat1, feat2, coarse_logits)
        return refined_logits

