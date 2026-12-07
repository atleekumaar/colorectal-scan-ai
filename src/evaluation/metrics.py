"""
Evaluation metrics for Colorectal Polyp Semantic Segmentation.
Includes Dice, IoU, Sensitivity (Recall), Specificity, and Precision.
"""

from typing import Dict, Tuple, Union
import torch
import torch.nn.functional as F
import numpy as np


def compute_confusion_matrix(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    threshold: float = 0.5
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes TP, FP, TN, FN for binary segmentation masks.
    y_pred: (B, 1, H, W) probabilities or binary predictions
    y_true: (B, 1, H, W) ground truth binary masks {0, 1}
    """
    preds = (y_pred >= threshold).float()
    targets = (y_true >= 0.5).float()

    tp = (preds * targets).sum(dim=(-2, -1))
    fp = (preds * (1.0 - targets)).sum(dim=(-2, -1))
    fn = ((1.0 - preds) * targets).sum(dim=(-2, -1))
    tn = ((1.0 - preds) * (1.0 - targets)).sum(dim=(-2, -1))

    return tp, fp, tn, fn


def dice_coefficient(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Dice Similarity Coefficient (DSC / F1 score).
    """
    tp, fp, _, fn = compute_confusion_matrix(y_pred, y_true, threshold)
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    return dice.mean()


def iou_score(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Intersection over Union (IoU / Jaccard Index).
    """
    tp, fp, _, fn = compute_confusion_matrix(y_pred, y_true, threshold)
    iou = (tp + eps) / (tp + fp + fn + eps)
    return iou.mean()


def sensitivity_score(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Sensitivity (Recall / True Positive Rate).
    """
    tp, _, _, fn = compute_confusion_matrix(y_pred, y_true, threshold)
    sens = (tp + eps) / (tp + fn + eps)
    return sens.mean()


def specificity_score(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Specificity (True Negative Rate).
    """
    _, fp, tn, _ = compute_confusion_matrix(y_pred, y_true, threshold)
    spec = (tn + eps) / (tn + fp + eps)
    return spec.mean()


def precision_score(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Precision (Positive Predictive Value).
    """
    tp, fp, _, _ = compute_confusion_matrix(y_pred, y_true, threshold)
    prec = (tp + eps) / (tp + fp + eps)
    return prec.mean()


def evaluate_batch(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6
) -> Dict[str, float]:
    """
    Computes full dictionary of segmentation metrics.
    """
    d = dice_coefficient(y_pred, y_true, threshold, eps).item()
    iou = iou_score(y_pred, y_true, threshold, eps).item()
    sens = sensitivity_score(y_pred, y_true, threshold, eps).item()
    spec = specificity_score(y_pred, y_true, threshold, eps).item()
    prec = precision_score(y_pred, y_true, threshold, eps).item()

    return {
        "dice": float(d),
        "iou": float(iou),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec)
    }


def boundary_f1_score(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    threshold: float = 0.5,
    tolerance: int = 2,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Computes Boundary F1-Score (BF1) with pixel tolerance (default 2px)
    using morphological boundary extraction.
    """
    preds = (y_pred >= threshold).float()
    targets = (y_true >= 0.5).float()

    # 1-pixel boundary extraction via 3x3 dilation - erosion
    def _edges(m: torch.Tensor) -> torch.Tensor:
        dil = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
        ero = -F.max_pool2d(-m, kernel_size=3, stride=1, padding=1)
        return ((dil - ero) > 0.5).float()

    pred_edges = _edges(preds)
    true_edges = _edges(targets)

    # Dilate by tolerance radius for matching
    tol_k = 2 * tolerance + 1
    pred_tol = F.max_pool2d(pred_edges, kernel_size=tol_k, stride=1, padding=tolerance)
    true_tol = F.max_pool2d(true_edges, kernel_size=tol_k, stride=1, padding=tolerance)

    pred_hits = (pred_edges * true_tol).sum(dim=(-2, -1))
    true_hits = (true_edges * pred_tol).sum(dim=(-2, -1))

    prec = (pred_hits + eps) / (pred_edges.sum(dim=(-2, -1)) + eps)
    rec = (true_hits + eps) / (true_edges.sum(dim=(-2, -1)) + eps)
    bf1 = (2.0 * prec * rec) / (prec + rec + eps)
    return bf1.mean()

