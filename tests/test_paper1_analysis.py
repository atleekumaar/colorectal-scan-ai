"""
Unit tests for Paper 1 statistical and subgroup analysis utilities.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.paper1_analysis import (
    compute_circularity_index,
    compute_image_quality_descriptors,
    stratify_by_terciles,
    compute_descriptive_stats,
    compute_paired_comparisons,
    correlate_quality_with_metrics
)


def test_circularity_index():
    # Filled circle should have high circularity (~0.85-1.0)
    y, x = np.ogrid[:128, :128]
    circle_mask = ((x - 64) ** 2 + (y - 64) ** 2 <= 30 ** 2).astype(np.float32)
    circ = compute_circularity_index(circle_mask)
    assert 0.80 <= circ <= 1.0, f"Expected high circularity for circle, got {circ}"

    # Empty mask should return 0.0
    assert compute_circularity_index(np.zeros((64, 64), dtype=np.float32)) == 0.0


def test_image_quality_descriptors():
    img = np.random.default_rng(42).uniform(0.0, 0.5, size=(64, 64, 3)).astype(np.float32)
    img[:8, :8, :] = 1.0  # saturated specular patch
    desc = compute_image_quality_descriptors(img)
    assert desc["contrast"] > 0.0
    assert desc["sharpness"] > 0.0
    assert 0.0 < desc["specular_highlights"] < 0.1


def test_stratify_and_statistical_tables():
    rng = np.random.default_rng(42)
    n = 30
    df = pd.DataFrame({
        "polyp_area_fraction": np.linspace(0.02, 0.40, n),
        "contrast": rng.uniform(0.1, 0.3, n),
        "sharpness": rng.uniform(100, 500, n),
        "specular_highlights": rng.uniform(0.0, 0.05, n),
        "unet_dice": rng.uniform(0.70, 0.85, n),
        "unet_iou": rng.uniform(0.60, 0.75, n),
        "unet_sensitivity": rng.uniform(0.75, 0.90, n),
        "resunetplusplus_dice": rng.uniform(0.72, 0.87, n),
        "resunetplusplus_iou": rng.uniform(0.62, 0.77, n),
        "resunetplusplus_sensitivity": rng.uniform(0.74, 0.88, n),
        "segformer_dice": rng.uniform(0.86, 0.96, n),
        "segformer_iou": rng.uniform(0.78, 0.90, n),
        "segformer_sensitivity": rng.uniform(0.88, 0.96, n)
    })

    strata = stratify_by_terciles(df["polyp_area_fraction"].tolist(), ("Small", "Medium", "Large"))
    assert set(strata) == {"Small", "Medium", "Large"}

    desc_stats = compute_descriptive_stats(df)
    assert len(desc_stats) == 3

    paired = compute_paired_comparisons(df)
    assert "segformer_vs_unet_dice" in paired
    assert paired["segformer_vs_unet_dice"]["holm_adjusted_significant"] is True

    corr = correlate_quality_with_metrics(df, model_name="segformer")
    assert "contrast_vs_segformer_dice" in corr
