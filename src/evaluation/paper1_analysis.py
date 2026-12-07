"""
Paper 1 Statistical & Subgroup Analysis Module:
- Polyp size and shape regularity (circularity index) stratification
- Image-quality descriptors (contrast, sharpness, specular highlights)
- Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction
- Descriptive statistics (mean, SD, median)
"""

from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import cv2
import scipy.stats as stats

from .hypothesis_testing import test_h1_segmentation_superiority, holm_bonferroni_correction


def compute_circularity_index(mask_np: np.ndarray) -> float:
    """
    Computes lesion shape regularity via circularity index:
    C = 4 * pi * Area / (Perimeter^2), clamped to [0, 1].
    mask_np: 2D binary array (H, W) with values in {0, 1}.
    """
    binary = (mask_np > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0

    total_area = sum(cv2.contourArea(c) for c in contours)
    total_perim = sum(cv2.arcLength(c, True) for c in contours)
    if total_perim <= 1e-6:
        return 0.0

    circularity = (4.0 * np.pi * total_area) / (total_perim ** 2)
    return float(np.clip(circularity, 0.0, 1.0))


def compute_image_quality_descriptors(img_np: np.ndarray) -> Dict[str, float]:
    """
    Computes per-image acquisition quality descriptors (Paper 1, Section 4.4):
    - contrast: RMS contrast (std of grayscale intensity in [0, 1])
    - sharpness: Variance of Laplacian on grayscale image
    - specular_highlights: Fraction of pixels with intensity > 0.94 (near saturation)
    img_np: (H, W, 3) float32 array in [0, 1].
    """
    img_u8 = (np.clip(img_np, 0.0, 1.0) * 255.0).astype(np.uint8)
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    contrast = float(np.std(gray))
    laplacian = cv2.Laplacian((gray * 255.0).astype(np.float64), cv2.CV_64F)
    sharpness = float(np.var(laplacian))
    specular_highlights = float(np.mean(gray > 0.94))

    return {
        "contrast": contrast,
        "sharpness": sharpness,
        "specular_highlights": specular_highlights
    }


def stratify_by_terciles(
    values: List[float],
    labels: Tuple[str, str, str] = ("Small", "Medium", "Large")
) -> List[str]:
    """
    Assigns each sample to one of three equal-frequency strata (terciles).
    """
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 3:
        return [labels[0]] * len(arr)

    q1, q2 = np.quantile(arr, [1.0 / 3.0, 2.0 / 3.0])
    strata = []
    for v in arr:
        if v <= q1:
            strata.append(labels[0])
        elif v <= q2:
            strata.append(labels[1])
        else:
            strata.append(labels[2])
    return strata


def compute_descriptive_stats(
    df_per_image: pd.DataFrame,
    models: Tuple[str, ...] = ("unet", "resunetplusplus", "segformer")
) -> List[Dict[str, Any]]:
    """
    Computes Table 3 descriptive statistics (mean, SD, median) for Dice, IoU, Sensitivity.
    """
    rows = []
    for m in models:
        dice_col = f"{m}_dice"
        iou_col = f"{m}_iou"
        sens_col = f"{m}_sensitivity"
        if dice_col not in df_per_image.columns:
            continue

        rows.append({
            "model": m,
            "dice_mean": float(df_per_image[dice_col].mean()),
            "dice_sd": float(df_per_image[dice_col].std(ddof=1)) if len(df_per_image) > 1 else 0.0,
            "dice_median": float(df_per_image[dice_col].median()),
            "iou_mean": float(df_per_image[iou_col].mean()),
            "iou_sd": float(df_per_image[iou_col].std(ddof=1)) if len(df_per_image) > 1 else 0.0,
            "sensitivity_mean": float(df_per_image[sens_col].mean()),
            "sensitivity_sd": float(df_per_image[sens_col].std(ddof=1)) if len(df_per_image) > 1 else 0.0
        })
    return rows


def compute_paired_comparisons(df_per_image: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes Table 2 paired Wilcoxon signed-rank comparisons between SegFormer-B0
    and CNN baselines with Holm-Bonferroni correction.
    """
    pairs = [
        ("segformer_vs_unet_dice", "unet", "dice"),
        ("segformer_vs_unet_iou", "unet", "iou"),
        ("segformer_vs_resunet_dice", "resunetplusplus", "dice"),
        ("segformer_vs_resunet_iou", "resunetplusplus", "iou"),
        ("segformer_vs_resunet_sensitivity", "resunetplusplus", "sensitivity")
    ]

    raw_results = {}
    p_vals = {}
    for key, base_model, metric in pairs:
        sf_col = f"segformer_{metric}"
        base_col = f"{base_model}_{metric}"
        if sf_col not in df_per_image.columns or base_col not in df_per_image.columns:
            continue

        res = test_h1_segmentation_superiority(
            df_per_image[sf_col].tolist(),
            df_per_image[base_col].tolist(),
            metric_name=metric
        )
        raw_results[key] = res
        p_vals[key] = res["p_value"]

    holm = holm_bonferroni_correction(p_vals, alpha=0.05) if p_vals else {}
    for key in raw_results:
        raw_results[key]["holm_adjusted_significant"] = holm[key]["statistically_significant"]
        raw_results[key]["holm_threshold_alpha"] = holm[key]["threshold_alpha"]

    return raw_results


def correlate_quality_with_metrics(
    df_per_image: pd.DataFrame,
    model_name: str = "segformer"
) -> Dict[str, Any]:
    """
    Computes Spearman correlations between image-quality descriptors
    (contrast, sharpness, specular_highlights) and per-image Dice & Sensitivity,
    with Holm-Bonferroni correction (Paper 1, Section 4.4).
    """
    descriptors = ["contrast", "sharpness", "specular_highlights"]
    metrics = [f"{model_name}_dice", f"{model_name}_sensitivity"]

    correlations = {}
    p_vals = {}
    for desc in descriptors:
        for met in metrics:
            if desc not in df_per_image.columns or met not in df_per_image.columns:
                continue
            rho, p_val = stats.spearmanr(df_per_image[desc], df_per_image[met])
            key = f"{desc}_vs_{met}"
            correlations[key] = {
                "descriptor": desc,
                "metric": met,
                "spearman_rho": float(rho) if not np.isnan(rho) else 0.0,
                "raw_p_value": float(p_val) if not np.isnan(p_val) else 1.0
            }
            p_vals[key] = correlations[key]["raw_p_value"]

    holm = holm_bonferroni_correction(p_vals, alpha=0.05) if p_vals else {}
    for key in correlations:
        correlations[key]["holm_significant"] = holm[key]["statistically_significant"]
        correlations[key]["holm_threshold_alpha"] = holm[key]["threshold_alpha"]

    return correlations
