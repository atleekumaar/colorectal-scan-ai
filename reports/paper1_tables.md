# Paper 1 Reproduced Results & Statistical Tables (n = 100 Test Images)

## Table 1 & 3: Overall Performance & Descriptive Statistics

| Model | Dice (Mean ± SD) | Dice (Median) | IoU (Mean ± SD) | Sensitivity (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: |
| **U-Net** | 0.7969 ± 0.2327 | 0.8936 | 0.7099 ± 0.2531 | 0.8068 ± 0.2538 |
| **ResUNet++** | 0.7448 ± 0.2664 | 0.8473 | 0.6505 ± 0.2776 | 0.7829 ± 0.2887 |
| **SegFormer-B0** | 0.8771 ± 0.1625 | 0.9326 | 0.8079 ± 0.1908 | 0.8813 ± 0.1882 |

## Table 2: Holm-Corrected Wilcoxon Signed-Rank Comparisons

| Comparison | Metric | Mean Δ | Median Δ | Win Rate | Raw p-value | Effect Size (r) | Holm Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SegFormer-B0 vs U-Net | Dice | +0.0802 | +0.0186 | 68/100 | 5.38e-06 | 0.440 | Yes |
| SegFormer-B0 vs U-Net | IoU | +0.0980 | +0.0331 | 68/100 | 4.29e-06 | 0.445 | Yes |
| SegFormer-B0 vs ResUNet++ | Dice | +0.1323 | +0.0449 | 78/100 | 2.69e-09 | 0.583 | Yes |
| SegFormer-B0 vs ResUNet++ | IoU | +0.1574 | +0.0652 | 78/100 | 1.47e-09 | 0.593 | Yes |
| SegFormer-B0 vs ResUNet++ | Sensitivity | +0.0984 | +0.0117 | 58/100 | 2.20e-03 | 0.285 | Yes |

## Table 4: Dice Score by Polyp Size

| Polyp Size | U-Net Dice | ResUNet++ Dice | SegFormer-B0 Dice |
| :--- | :---: | :---: | :---: |
| Small | 0.7579 | 0.6568 | **0.8602** |
| Medium | 0.8529 | 0.8196 | **0.9278** |
| Large | 0.7810 | 0.7606 | **0.8438** |

## Table 5: Dice Score by Shape Regularity (Circularity Index)

| Circularity | U-Net Dice | ResUNet++ Dice | SegFormer-B0 Dice |
| :--- | :---: | :---: | :---: |
| Low | 0.6677 | 0.6350 | **0.7914** |
| Medium | 0.8619 | 0.8248 | **0.9120** |
| High | 0.8650 | 0.7779 | **0.9305** |

## Section 4.4: Image-Quality Spearman Correlations (SegFormer-B0)

| Descriptor | Metric | Spearman ρ | Raw p-value | Holm Significant? |
| :--- | :---: | :---: | :---: | :---: |
| contrast | segformer_dice | -0.1545 | 0.1249 | No |
| contrast | segformer_sensitivity | -0.1516 | 0.1321 | No |
| sharpness | segformer_dice | -0.1048 | 0.2992 | No |
| sharpness | segformer_sensitivity | -0.0520 | 0.6070 | No |
| specular_highlights | segformer_dice | -0.2312 | 0.0206 | No |
| specular_highlights | segformer_sensitivity | -0.1210 | 0.2305 | No |
