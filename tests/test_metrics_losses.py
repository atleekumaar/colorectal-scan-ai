"""
Unit tests for evaluation metrics and losses.
"""

import sys
import os
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.metrics import (
    dice_coefficient,
    iou_score,
    sensitivity_score,
    specificity_score,
    precision_score,
    evaluate_batch
)
from src.evaluation.losses import DiceLoss, CombinedLoss


def test_perfect_metrics():
    # Identical predictions and targets
    y_true = torch.ones((2, 1, 256, 256))
    y_pred = torch.ones((2, 1, 256, 256))

    d = dice_coefficient(y_pred, y_true).item()
    iou = iou_score(y_pred, y_true).item()
    sens = sensitivity_score(y_pred, y_true).item()
    prec = precision_score(y_pred, y_true).item()

    assert abs(d - 1.0) < 1e-4
    assert abs(iou - 1.0) < 1e-4
    assert abs(sens - 1.0) < 1e-4
    assert abs(prec - 1.0) < 1e-4


def test_combined_loss_backward():
    loss_fn = CombinedLoss()
    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    target = (torch.rand(2, 1, 64, 64) > 0.5).float()

    loss = loss_fn(logits, target)
    assert loss.item() > 0.0
    loss.backward()
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any()

