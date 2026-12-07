"""
SegFormer Architectures (B0, B2, B4) for Semantic Segmentation.
Backbones: nvidia/mit-b0 (~3.7M), nvidia/mit-b2 (~27.4M), nvidia/mit-b4 (~64.1M).
Input: (B, 3, 256, 256) -> Output: (B, 1, 256, 256) raw logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerConfig


class SegFormerVariant(nn.Module):
    """
    Generic SegFormer wrapper for binary semantic segmentation.
    Interpolates logits back to original input resolution.
    """
    def __init__(self, variant: str = "b0", pretrained: bool = True, num_classes: int = 1):
        super().__init__()
        self.variant = variant.lower()
        self.num_classes = num_classes
        backbone_id = f"nvidia/mit-{self.variant}"

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                backbone_id,
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
        else:
            config = SegformerConfig.from_pretrained(backbone_id, num_labels=num_classes)
            self.model = SegformerForSemanticSegmentation(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        outputs = self.model(pixel_values=x)
        logits = outputs.logits  # (B, num_classes, H/4, W/4)
        return F.interpolate(
            logits,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )


class SegFormerB0(SegFormerVariant):
    """SegFormer-B0 (~3.7M parameters)."""
    def __init__(self, pretrained: bool = True, num_classes: int = 1):
        super().__init__(variant="b0", pretrained=pretrained, num_classes=num_classes)


class SegFormerB2(SegFormerVariant):
    """SegFormer-B2 (~27.4M parameters)."""
    def __init__(self, pretrained: bool = True, num_classes: int = 1):
        super().__init__(variant="b2", pretrained=pretrained, num_classes=num_classes)


class SegFormerB4(SegFormerVariant):
    """SegFormer-B4 (~64.1M parameters)."""
    def __init__(self, pretrained: bool = True, num_classes: int = 1):
        super().__init__(variant="b4", pretrained=pretrained, num_classes=num_classes)
