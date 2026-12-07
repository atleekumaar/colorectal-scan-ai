"""
Statistical Hypothesis Testing for Paper 1:
Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction and effect size.
"""

from typing import Dict, List, Any
import numpy as np
import scipy.stats as stats


def test_h1_segmentation_superiority(
    segformer_scores: List[float],
    baseline_scores: List[float],
    metric_name: str = "dice"
) -> Dict[str, Any]:
    """
    Paired Wilcoxon signed-rank test comparing SegFormer-B0 against a baseline
    on per-image test scores.
    """
    diffs = np.array(segformer_scores) - np.array(baseline_scores)
    stat, p_val = stats.wilcoxon(segformer_scores, baseline_scores, alternative="greater")

    n = len(segformer_scores)
    z_score = stats.norm.ppf(1.0 - p_val) if p_val < 0.5 else 0.0
    r_effect = abs(z_score) / np.sqrt(n) if n > 0 else 0.0
    win_count = int(np.sum(diffs > 0))

    return {
        "metric": metric_name,
        "mean_segformer": float(np.mean(segformer_scores)),
        "mean_baseline": float(np.mean(baseline_scores)),
        "mean_difference": float(np.mean(diffs)),
        "median_difference": float(np.median(diffs)),
        "win_count": win_count,
        "total_images": n,
        "wilcoxon_statistic": float(stat),
        "p_value": float(p_val),
        "effect_size_r": float(r_effect),
        "statistically_significant_0_05": bool(p_val < 0.05)
    }


def holm_bonferroni_correction(
    p_values: Dict[str, float],
    alpha: float = 0.05
) -> Dict[str, Dict[str, Any]]:
    """
    Applies Holm-Bonferroni step-down correction for multiple comparisons.
    """
    sorted_tests = sorted(p_values.items(), key=lambda x: x[1])
    m = len(sorted_tests)
    results = {}

    for rank, (test_name, p_val) in enumerate(sorted_tests):
        adjusted_alpha = alpha / (m - rank)
        results[test_name] = {
            "p_value_raw": float(p_val),
            "rank": rank + 1,
            "threshold_alpha": float(adjusted_alpha),
            "statistically_significant": bool(p_val < adjusted_alpha)
        }

    return results
