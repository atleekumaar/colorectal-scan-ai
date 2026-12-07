"""
Generates Paper 1 Qualitative Figures (Fig. 4 & Fig. 5) and clean Markdown Tables
from the actual trained checkpoints and reproduced test evaluation results.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_model
from src.data.dataset import KvasirSegDataset
from src.data.splits import load_split_paths


def load_trained_model(model_name: str, ckpt_dir: str, device: torch.device):
    model = get_model(model_name, pretrained=False if model_name == "segformer" else True)
    ckpt_path = os.path.join(ckpt_dir, f"best_{model_name}.pth")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def select_representative_cases(df: pd.DataFrame) -> list:
    """
    Selects 4 representative cases: Small, Medium, Large, and Difficult (lowest SegFormer Dice).
    """
    difficult_row = df.sort_values("segformer_dice", ascending=True).iloc[0]
    remaining = df[df["image_name"] != difficult_row["image_name"]]

    cases = []
    for stratum in ["Small", "Medium", "Large"]:
        sub = remaining[remaining["size_stratum"] == stratum]
        if len(sub) > 0:
            # Pick a representative case near median SegFormer Dice in that stratum
            sub_sorted = sub.sort_values("segformer_dice")
            chosen = sub_sorted.iloc[len(sub_sorted) // 2]
            cases.append((stratum, chosen["image_name"], float(chosen["segformer_dice"])))

    cases.append(("Difficult", difficult_row["image_name"], float(difficult_row["segformer_dice"])))
    return cases


def make_error_overlay(img_np: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    """
    Paper 1 Fig. 5 color coding:
    - Yellow [1, 1, 0]: Agreement / TP (gt=1 & pred=1)
    - Green  [0, 1, 0]: Missed GT / FN (gt=1 & pred=0)
    - Red    [1, 0, 0]: False Positive / FP (gt=0 & pred=1)
    """
    overlay = img_np.copy()
    tp = (gt_mask > 0.5) & (pred_mask > 0.5)
    fn = (gt_mask > 0.5) & (pred_mask <= 0.5)
    fp = (gt_mask <= 0.5) & (pred_mask > 0.5)

    alpha = 0.55
    color_map = np.zeros_like(overlay)
    color_map[tp] = [1.0, 1.0, 0.0]  # Yellow
    color_map[fn] = [0.0, 1.0, 0.0]  # Green
    color_map[fp] = [1.0, 0.0, 0.0]  # Red

    mask_any = tp | fn | fp
    overlay[mask_any] = (1.0 - alpha) * overlay[mask_any] + alpha * color_map[mask_any]
    return np.clip(overlay, 0.0, 1.0)


def make_segformer_contour_overlay(img_np: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    overlay = img_np.copy()
    fg = pred_mask > 0.5
    overlay[fg] = 0.65 * overlay[fg] + 0.35 * np.array([0.0, 0.9, 1.0])
    return np.clip(overlay, 0.0, 1.0)


def generate_qualitative_figures(
    test_split: str,
    per_image_csv: str,
    ckpt_dir: str,
    fig_dir: str,
    device: torch.device
):
    os.makedirs(fig_dir, exist_ok=True)
    df = pd.read_csv(per_image_csv)
    cases = select_representative_cases(df)

    imgs, masks = load_split_paths(test_split)
    dataset = KvasirSegDataset(imgs, masks, image_size=(256, 256))
    name_to_idx = {os.path.basename(p): i for i, p in enumerate(imgs)}

    models = {
        "unet": load_trained_model("unet", ckpt_dir, device),
        "resunetplusplus": load_trained_model("resunetplusplus", ckpt_dir, device),
        "segformer": load_trained_model("segformer", ckpt_dir, device)
    }

    # Fig 4: 4 rows x 6 cols (Input, GT, U-Net, ResUNet++, SegFormer-B0, SegFormer Overlay)
    fig4, axes4 = plt.subplots(len(cases), 6, figsize=(16, 3.0 * len(cases)))
    col_titles4 = ["Input Image", "Ground Truth", "U-Net", "ResUNet++", "SegFormer-B0", "SegFormer Overlay"]

    # Fig 5: 4 rows x 3 cols (Input, Ground Truth, Error Overlay)
    fig5, axes5 = plt.subplots(len(cases), 3, figsize=(10, 3.2 * len(cases)))
    col_titles5 = ["Input Image", "Ground Truth", "SegFormer-B0 Error Overlay"]

    with torch.no_grad():
        for r_idx, (label, fname, sf_dice) in enumerate(cases):
            ds_idx = name_to_idx[fname]
            img_t, mask_t, _ = dataset[ds_idx]
            img_b = img_t.unsqueeze(0).to(device)

            img_np = img_t.permute(1, 2, 0).numpy()
            gt_np = mask_t.squeeze(0).numpy()

            preds = {}
            for m_name, model in models.items():
                prob = torch.sigmoid(model(img_b)).squeeze().cpu().numpy()
                preds[m_name] = (prob >= 0.5).astype(np.float32)

            # Populate Fig 4
            panels4 = [
                img_np,
                gt_np,
                preds["unet"],
                preds["resunetplusplus"],
                preds["segformer"],
                make_segformer_contour_overlay(img_np, preds["segformer"])
            ]
            for c_idx, panel in enumerate(panels4):
                ax = axes4[r_idx, c_idx]
                if c_idx in (1, 2, 3, 4):
                    ax.imshow(panel, cmap="gray")
                else:
                    ax.imshow(panel)
                if r_idx == 0:
                    ax.set_title(col_titles4[c_idx], fontsize=10, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel(f"{label}\n(Dice={sf_dice:.3f})", fontsize=9, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])

            # Populate Fig 5
            err_ov = make_error_overlay(img_np, gt_np, preds["segformer"])
            panels5 = [img_np, gt_np, err_ov]
            for c_idx, panel in enumerate(panels5):
                ax = axes5[r_idx, c_idx]
                if c_idx == 1:
                    ax.imshow(panel, cmap="gray")
                else:
                    ax.imshow(panel)
                if r_idx == 0:
                    ax.set_title(col_titles5[c_idx], fontsize=10, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel(f"{label}\n({fname})", fontsize=8, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])

    fig4.suptitle("Figure 4: Qualitative Comparison on Representative Cases (Small, Medium, Large, Difficult)", fontsize=12, fontweight="bold")
    fig4.tight_layout(rect=[0, 0, 1, 0.97])
    fig4_path = os.path.join(fig_dir, "fig4_qualitative_comparison.png")
    fig4.savefig(fig4_path, dpi=300)
    plt.close(fig4)

    legend_handles = [
        Patch(facecolor="yellow", label="Agreement (TP)"),
        Patch(facecolor="lime", label="Missed GT (FN)"),
        Patch(facecolor="red", label="False Positive (FP)")
    ]
    fig5.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=9)
    fig5.suptitle("Figure 5: SegFormer-B0 Error Overlay Analysis", fontsize=12, fontweight="bold")
    fig5.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig5_path = os.path.join(fig_dir, "fig5_segformer_error_overlays.png")
    fig5.savefig(fig5_path, dpi=300)
    plt.close(fig5)
    print(f"Saved {fig4_path} and {fig5_path}")


def write_markdown_tables(results_json_path: str, output_md_path: str):
    with open(results_json_path, "r") as f:
        res = json.load(f)

    desc = {r["model"]: r for r in res["descriptive_statistics"]}
    paired = res["paired_wilcoxon_holm"]
    size_tbl = res["dice_by_size"]
    circ_tbl = res["dice_by_circularity"]
    qual = res["image_quality_correlations_segformer"]

    lines = [
        "# Paper 1 Reproduced Results & Statistical Tables (n = 100 Test Images)",
        "",
        "## Table 1 & 3: Overall Performance & Descriptive Statistics",
        "",
        "| Model | Dice (Mean ± SD) | Dice (Median) | IoU (Mean ± SD) | Sensitivity (Mean ± SD) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m, label in [("unet", "U-Net"), ("resunetplusplus", "ResUNet++"), ("segformer", "SegFormer-B0")]:
        r = desc[m]
        lines.append(
            f"| **{label}** | {r['dice_mean']:.4f} ± {r['dice_sd']:.4f} | {r['dice_median']:.4f} | "
            f"{r['iou_mean']:.4f} ± {r['iou_sd']:.4f} | {r['sensitivity_mean']:.4f} ± {r['sensitivity_sd']:.4f} |"
        )

    lines += [
        "",
        "## Table 2: Holm-Corrected Wilcoxon Signed-Rank Comparisons",
        "",
        "| Comparison | Metric | Mean Δ | Median Δ | Win Rate | Raw p-value | Effect Size (r) | Holm Significant? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]
    labels_map = {
        "segformer_vs_unet_dice": ("SegFormer-B0 vs U-Net", "Dice"),
        "segformer_vs_unet_iou": ("SegFormer-B0 vs U-Net", "IoU"),
        "segformer_vs_resunet_dice": ("SegFormer-B0 vs ResUNet++", "Dice"),
        "segformer_vs_resunet_iou": ("SegFormer-B0 vs ResUNet++", "IoU"),
        "segformer_vs_resunet_sensitivity": ("SegFormer-B0 vs ResUNet++", "Sensitivity")
    }
    for k, (comp, met) in labels_map.items():
        v = paired[k]
        sig = "Yes" if v["holm_adjusted_significant"] else "No"
        lines.append(
            f"| {comp} | {met} | +{v['mean_difference']:.4f} | +{v['median_difference']:.4f} | "
            f"{v['win_count']}/{v['total_images']} | {v['p_value']:.2e} | {v['effect_size_r']:.3f} | {sig} |"
        )

    lines += [
        "",
        "## Table 4: Dice Score by Polyp Size",
        "",
        "| Polyp Size | U-Net Dice | ResUNet++ Dice | SegFormer-B0 Dice |",
        "| :--- | :---: | :---: | :---: |"
    ]
    for s in ["Small", "Medium", "Large"]:
        lines.append(
            f"| {s} | {size_tbl['unet_dice'][s]:.4f} | {size_tbl['resunetplusplus_dice'][s]:.4f} | **{size_tbl['segformer_dice'][s]:.4f}** |"
        )

    lines += [
        "",
        "## Table 5: Dice Score by Shape Regularity (Circularity Index)",
        "",
        "| Circularity | U-Net Dice | ResUNet++ Dice | SegFormer-B0 Dice |",
        "| :--- | :---: | :---: | :---: |"
    ]
    for c in ["Low", "Medium", "High"]:
        lines.append(
            f"| {c} | {circ_tbl['unet_dice'][c]:.4f} | {circ_tbl['resunetplusplus_dice'][c]:.4f} | **{circ_tbl['segformer_dice'][c]:.4f}** |"
        )

    lines += [
        "",
        "## Section 4.4: Image-Quality Spearman Correlations (SegFormer-B0)",
        "",
        "| Descriptor | Metric | Spearman ρ | Raw p-value | Holm Significant? |",
        "| :--- | :---: | :---: | :---: | :---: |"
    ]
    for k, v in qual.items():
        sig = "Yes" if v["holm_significant"] else "No"
        lines.append(
            f"| {v['descriptor']} | {v['metric']} | {v['spearman_rho']:.4f} | {v['raw_p_value']:.4f} | {sig} |"
        )

    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved Markdown tables to {output_md_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generate_qualitative_figures(
        test_split="data/splits/test_split.csv",
        per_image_csv="reports/paper1_per_image_metrics.csv",
        ckpt_dir="checkpoints",
        fig_dir="reports/figures",
        device=device
    )
    write_markdown_tables(
        results_json_path="reports/paper1_results.json",
        output_md_path="reports/paper1_tables.md"
    )


if __name__ == "__main__":
    main()
