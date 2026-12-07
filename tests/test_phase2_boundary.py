"""
Unit tests for Phase 2 Boundary-Refined SegFormer, BoundaryAwareLoss, and Boundary F1.
"""

import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.segformer_boundary import BoundaryRefinementHead
from src.evaluation.losses import BoundaryAwareLoss
from src.evaluation.metrics import boundary_f1_score


def test_boundary_refinement_head():
    head = BoundaryRefinementHead(c1_channels=64, c2_channels=128, mid_channels=32)
    f1 = torch.randn(2, 64, 64, 64)
    f2 = torch.randn(2, 128, 32, 32)
    coarse = torch.randn(2, 1, 256, 256)
    refined = head(f1, f2, coarse)
    assert refined.shape == (2, 1, 256, 256)


def test_boundary_aware_loss_and_bf1():
    loss_fn = BoundaryAwareLoss()
    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    targets = torch.zeros(2, 1, 64, 64)
    targets[:, :, 16:48, 16:48] = 1.0

    loss = loss_fn(logits, targets)
    assert loss.item() > 0.0
    loss.backward()
    assert logits.grad is not None and not torch.isnan(logits.grad).any()

    bf1_perfect = boundary_f1_score(targets, targets).item()
    assert abs(bf1_perfect - 1.0) < 1e-4

