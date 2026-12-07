"""
Evaluation module exports.
"""

from .metrics import (
    compute_confusion_matrix,
    dice_coefficient,
    iou_score,
    sensitivity_score,
    specificity_score,
    precision_score,
    evaluate_batch,
    boundary_f1_score
)
from .losses import DiceLoss, CombinedLoss, FocalTverskyLoss, BoundaryAwareLoss
from .hypothesis_testing import (
    test_h1_segmentation_superiority,
    holm_bonferroni_correction
)
from .paper1_analysis import (
    compute_circularity_index,
    compute_image_quality_descriptors,
    stratify_by_terciles,
    compute_descriptive_stats,
    compute_paired_comparisons,
    correlate_quality_with_metrics
)

__all__ = [
    "compute_confusion_matrix",
    "dice_coefficient",
    "iou_score",
    "sensitivity_score",
    "specificity_score",
    "precision_score",
    "evaluate_batch",
    "boundary_f1_score",
    "DiceLoss",
    "CombinedLoss",
    "FocalTverskyLoss",
    "BoundaryAwareLoss",
    "test_h1_segmentation_superiority",
    "holm_bonferroni_correction",
    "compute_circularity_index",
    "compute_image_quality_descriptors",
    "stratify_by_terciles",
    "compute_descriptive_stats",
    "compute_paired_comparisons",
    "correlate_quality_with_metrics"
]
