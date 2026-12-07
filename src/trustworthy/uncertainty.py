"""
Phase 4 Uncertainty Quantification:
- Predictive Shannon Entropy (global, boundary, interior)
- 4-fold Test-Time Augmentation (TTA) variance
- Pixel-level Error Detection AUROC / AUPRC
- Image-level Selective Prediction (Risk-Coverage & AURC)
"""

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.integrate import trapezoid
from sklearn.metrics import roc_auc_score, average_precision_score


def compute_pixel_entropy(probs: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    p = torch.clamp(probs, min=eps, max=1.0 - eps)
    return -(p * torch.log2(p) + (1.0 - p) * torch.log2(1.0 - p))


def extract_boundary_and_interior(mask: torch.Tensor, kernel_size: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=pad)
    boundary = ((dilated - eroded) > 0.5).float()
    interior = (eroded > 0.5).float()
    return boundary, interior


@torch.no_grad()
def tta_predict(model: nn.Module, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    4-fold geometric TTA: Identity, HFlip, VFlip, 180-Rot.
    Returns (mean_prob, variance_map).
    """
    p1 = torch.sigmoid(model(image))
    p2 = torch.flip(torch.sigmoid(model(torch.flip(image, dims=[3]))), dims=[3])
    p3 = torch.flip(torch.sigmoid(model(torch.flip(image, dims=[2]))), dims=[2])
    p4 = torch.flip(torch.sigmoid(model(torch.flip(image, dims=[2, 3]))), dims=[2, 3])
    stack = torch.stack([p1, p2, p3, p4], dim=0)
    return stack.mean(dim=0), stack.var(dim=0, unbiased=False)


def evaluate_pixel_error_detection(
    uncertainty_map: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    max_pixels: int = 100000
) -> Dict[str, float]:
    unc = uncertainty_map.reshape(-1)
    err = (np.abs(pred_mask.reshape(-1) - gt_mask.reshape(-1)) > 0.5).astype(np.int32)

    if err.sum() == 0 or err.sum() == len(err):
        return {"auroc": 0.5, "auprc": float(err.mean())}

    if len(unc) > max_pixels:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(unc), size=max_pixels, replace=False)
        unc, err = unc[idx], err[idx]

    return {
        "auroc": float(roc_auc_score(err, unc)),
        "auprc": float(average_precision_score(err, unc))
    }


def compute_selective_prediction(
    image_uncertainties: List[float],
    image_dices: List[float]
) -> Dict[str, object]:
    unc = np.asarray(image_uncertainties, dtype=np.float64)
    risks = 1.0 - np.asarray(image_dices, dtype=np.float64)
    order = np.argsort(unc)  # lowest uncertainty first

    coverages = [0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    sel_risks = []
    n = len(unc)
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        sel_risks.append(float(np.mean(risks[order[:k]])))

    aurc = float(trapezoid(sel_risks, coverages))
    return {
        "coverages": coverages,
        "selective_risks": sel_risks,
        "risk_at_50pct": sel_risks[2],
        "risk_at_80pct": sel_risks[4],
        "risk_at_100pct": sel_risks[5],
        "aurc": aurc
    }
