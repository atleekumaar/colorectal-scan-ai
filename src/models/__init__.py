"""
Model factory for Colorectal Polyp Segmentation models.
"""

import torch.nn as nn

from .unet import UNet
from .resunetplusplus import ResUNetPlusPlus
from .segformer import SegFormerB0, SegFormerB2, SegFormerB4
from .segformer_boundary import SegFormerB2Boundary
from .hsnet import HSNet

__all__ = ["UNet", "ResUNetPlusPlus", "SegFormerB0", "SegFormerB2", "SegFormerB4", "SegFormerB2Boundary", "HSNet", "get_model"]


def get_model(model_name: str, in_channels: int = 3, out_channels: int = 1, pretrained: bool = True) -> nn.Module:
    """
    Instantiate model by standard name.
    Supported: 'unet', 'resunetplusplus', 'segformer' (b0), 'segformer_b2', 'segformer_b2_edge', 'segformer_b4', 'hsnet'
    """
    normalized = model_name.lower().replace("-", "").replace("_", "")
    if normalized == "unet":
        return UNet(in_channels=in_channels, out_channels=out_channels)
    elif normalized in ("resunet", "resunetplusplus", "resunetpp"):
        return ResUNetPlusPlus(in_channels=in_channels, out_channels=out_channels)
    elif normalized in ("segformer", "segformerb0"):
        return SegFormerB0(pretrained=pretrained, num_classes=out_channels)
    elif normalized == "segformerb2":
        return SegFormerB2(pretrained=pretrained, num_classes=out_channels)
    elif normalized in ("segformerb2edge", "segformerb2boundary"):
        return SegFormerB2Boundary(pretrained=pretrained, num_classes=out_channels)
    elif normalized == "segformerb4":
        return SegFormerB4(pretrained=pretrained, num_classes=out_channels)
    elif normalized == "hsnet":
        return HSNet(pretrained=pretrained, out_channels=out_channels)
    else:
        raise ValueError(
            f"Unknown model name '{model_name}'. "
            "Supported: 'unet', 'resunetplusplus', 'segformer', 'segformer_b2', 'segformer_b4', 'hsnet'"
        )
