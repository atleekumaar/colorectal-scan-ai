"""
Unit tests for Phase 4 Trustworthy AI modules.
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import UNet
from src.trustworthy.uncertainty import (
    compute_pixel_entropy,
    extract_boundary_and_interior,
    evaluate_pixel_error_detection,
    compute_selective_prediction
)
from src.trustworthy.calibration import compute_calibration_metrics, TemperatureScaler
from src.trustworthy.explainability import integrated_gradients, evaluate_morf_lerf_aopc
from src.trustworthy.robustness import apply_endoscopic_corruption


def test_entropy_and_selective_prediction():
    p = torch.tensor([0.0, 0.5, 1.0])
    h = compute_pixel_entropy(p)
    assert h[1] > h[0] and h[1] > h[2]

    mask = torch.zeros(1, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1.0
    bnd, inte = extract_boundary_and_interior(mask)
    assert bnd.sum() > 0 and inte.sum() > 0

    sel = compute_selective_prediction([0.1, 0.2, 0.3, 0.4, 0.5], [0.95, 0.90, 0.85, 0.70, 0.50])
    assert sel["risk_at_50pct"] < sel["risk_at_100pct"]


def test_calibration_and_temperature():
    logits = torch.randn(2, 1, 32, 32)
    targets = (torch.rand(2, 1, 32, 32) > 0.5).float()
    probs = torch.sigmoid(logits).numpy()
    m = compute_calibration_metrics(probs, targets.numpy())
    assert 0.0 <= m["ece"] <= 1.0

    scaler = TemperatureScaler()
    t = scaler.fit(logits, targets)
    assert 0.05 <= t <= 10.0


def test_explainability_and_corruptions():
    model = UNet(3, 1)
    img = torch.rand(1, 3, 64, 64)
    target = (torch.rand(1, 1, 64, 64) > 0.5).float()
    attr = integrated_gradients(model, img, target, steps=4)
    assert attr.shape == (1, 1, 64, 64)
    aopc = evaluate_morf_lerf_aopc(model, img, attr, target, steps=2)
    assert "morf_aopc" in aopc and "lerf_aopc" in aopc

    for c in ["gaussian_blur", "contrast_attenuation", "brightness_shift", "gaussian_noise", "specular_highlights", "jpeg_compression"]:
        out = apply_endoscopic_corruption(img[0], c, severity=3)
        assert out.shape == (3, 64, 64)
        assert 0.0 <= out.min() and out.max() <= 1.0
