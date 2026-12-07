"""
Unit tests for model architectures.
"""

import sys
import os
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import UNet, ResUNetPlusPlus, SegFormerB0, get_model


def test_unet_architecture():
    model = UNet(in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 256, 256)
    out = model(x)
    assert out.shape == (2, 1, 256, 256), f"Unexpected shape {out.shape}"
    param_count = sum(p.numel() for p in model.parameters())
    assert 30_000_000 < param_count < 32_000_000, f"UNet params {param_count} outside expected range"


def test_resunetplusplus_architecture():
    model = ResUNetPlusPlus(in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 256, 256)
    out = model(x)
    assert out.shape == (2, 1, 256, 256), f"Unexpected shape {out.shape}"
    param_count = sum(p.numel() for p in model.parameters())
    assert 30_000_000 < param_count < 55_000_000, f"ResUNet++ params {param_count} outside expected range"


def test_model_factory():
    for name in ["unet", "resunetplusplus"]:
        m = get_model(name)
        assert isinstance(m, torch.nn.Module)


def test_hsnet_architecture():
    model = get_model("hsnet", pretrained=False)
    x = torch.randn(2, 3, 256, 256)
    out = model(x)
    assert out.shape == (2, 1, 256, 256), f"Unexpected HSNet shape {out.shape}"
