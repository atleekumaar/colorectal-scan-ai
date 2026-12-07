"""
Loss functions for Colorectal Polyp Segmentation.
Combined Loss = Binary Cross Entropy With Logits + Soft Dice Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice Loss operating on probabilities or sigmoid-activated logits.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Flatten spatial dimensions
        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)

        intersection = (probs_flat * targets_flat).sum(dim=-1)
        cardinality = probs_flat.sum(dim=-1) + targets_flat.sum(dim=-1)

        dice = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Combined BCEWithLogitsLoss + DiceLoss as used in the paper.
    """
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss(eps=eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = self.bce_loss(logits, targets)
        probs = torch.sigmoid(logits)
        dice = self.dice_loss(probs, targets)
        return self.bce_weight * bce + self.dice_weight * dice


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky Loss (Abraham & Khan, 2019) to handle small/flat polyps
    by weighting false negatives (beta) higher than false positives (alpha).
    """
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, gamma: float = 0.75, eps: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.eps = eps

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = probs.view(probs.size(0), -1)
        t = targets.view(targets.size(0), -1)
        tp = (p * t).sum(dim=-1)
        fp = (p * (1.0 - t)).sum(dim=-1)
        fn = ((1.0 - p) * t).sum(dim=-1)
        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return ((1.0 - tversky) ** self.gamma).mean()


class BoundaryAwareLoss(nn.Module):
    """
    Phase 2 Loss: Combined BCEWithLogits + Dice + Focal Tversky + Morphological Boundary BCE.
    """
    def __init__(self, boundary_weight: float = 0.5, tversky_weight: float = 0.5, kernel_size: int = 5):
        super().__init__()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()
        self.tversky_loss = FocalTverskyLoss()
        self.boundary_weight = boundary_weight
        self.tversky_weight = tversky_weight
        self.kernel_size = kernel_size

    def _extract_boundary(self, mask: torch.Tensor) -> torch.Tensor:
        pad = self.kernel_size // 2
        dilated = F.max_pool2d(mask, kernel_size=self.kernel_size, stride=1, padding=pad)
        eroded = -F.max_pool2d(-mask, kernel_size=self.kernel_size, stride=1, padding=pad)
        return ((dilated - eroded) > 0.5).float()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = self.bce_loss(logits, targets)
        probs = torch.sigmoid(logits)
        dice = self.dice_loss(probs, targets)
        tversky = self.tversky_loss(probs, targets)

        # Boundary-band weighted BCE
        boundary_band = self._extract_boundary(targets)
        bce_pixel = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        boundary_bce = (bce_pixel * boundary_band).sum() / boundary_band.sum().clamp(min=1.0)

        return bce + dice + self.tversky_weight * tversky + self.boundary_weight * boundary_bce

