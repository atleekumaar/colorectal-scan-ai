"""
Paper 1 Full Evaluation & Statistical Analysis Runner:
Evaluates U-Net, ResUNet++, and SegFormer-B0 on the frozen 100-image test split,
computes Tables 1-5, Section 4.4 image-quality correlations, and saves Paper 1 figures.
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_model
from src.data.dataset import KvasirSegDataset
from src.data.splits import load_split_paths
from src.evaluation.metrics import dice_coefficient, iou_score, sensitivity_score
from src.evaluation.paper1_analysis import (
    compute_circularity_index,
    compute_image_quality_descriptors,
    stratify_by_terciles,
    compute_descriptive_stats,
    compute_paired_comparisons,
    correlate_quality_with_metrics
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Paper 1 complete evaluation")
    parser.add_argument("--test-split", type=str, default="data/splits/test_split.csv")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--output-dir", type=str, default="reports")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_trained_model(model_name: str, ckpt_dir: str, device: torch.device):
    model = get_model(model_name, pretrained=False if model_name == "segformer" else True)
    ckpt_path = os.path.join(ckpt_dir, f"best_{model_name}.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def generate_figures(df: pd.DataFrame, desc_stats: list, fig_dir: str):
    os.makedirs(fig_dir, exist_ok=True)
    models = ["unet", "resunetplusplus", "segformer"]
    labels = ["U-Net", "ResUNet++", "SegFormer-B0"]

    # Fig 1: Mean Dice, IoU, Sensitivity comparison
    dice_means = [next(r["dice_mean"] for r in desc_stats if r["model"] == m) for m in models]
    iou_means = [next(r["iou_mean"] for r in desc_stats if r["model"] == m) for m in models]
    sens_means = [next(r["sensitivity_mean"] for r in desc_stats if r["model"] == m) for m in models]

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, dice_means, width, label="Dice")
    ax.bar(x, iou_means, width, label="IoU")
    ax.bar(x + width, sens_means, width, label="Sensitivity")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Overall Segmentation Performance on Test Set (n=100)")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_overall_metrics.png"), dpi=300)
    plt.close()

    # Fig 2: Per-image Dice distribution boxplot
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot([df[f"{m}_dice"].values for m in models], tick_labels=labels, showmeans=True)
    ax.set_ylabel("Dice Score")
    ax.set_title("Per-Image Dice Score Distribution")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig2_dice_boxplot.png"), dpi=300)
    plt.close()

    # Fig 3: Dice by polyp size stratum
    size_strata = ["Small", "Medium", "Large"]
    fig, ax = plt.subplots(figsize=(8, 5))
    sx = np.arange(len(size_strata))
    for idx, (m, lbl) in enumerate(zip(models, labels)):
        vals = [df[df["size_stratum"] == s][f"{m}_dice"].mean() for s in size_strata]
        ax.bar(sx + (idx - 1) * width, vals, width, label=lbl)
    ax.set_xticks(sx)
    ax.set_xticklabels(size_strata)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean Dice")
    ax.set_title("Mean Dice by Polyp Size Category")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig3_dice_by_polyp_size.png"), dpi=300)
    plt.close()


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    imgs, masks = load_split_paths(args.test_split)
    dataset = KvasirSegDataset(imgs, masks, image_size=(256, 256))

    model_names = ["unet", "resunetplusplus", "segformer"]
    loaded_models = {m: load_trained_model(m, args.checkpoint_dir, device) for m in model_names}

    records = []
    with torch.no_grad():
        for idx in range(len(dataset)):
            img_t, mask_t, fname = dataset[idx]
            img_b = img_t.unsqueeze(0).to(device)
            mask_b = mask_t.unsqueeze(0).to(device)

            mask_np = mask_t.squeeze(0).numpy()
            img_np = img_t.permute(1, 2, 0).numpy()
            qual = compute_image_quality_descriptors(img_np)

            row = {
                "image_name": fname,
                "polyp_area_fraction": float(np.mean(mask_np)),
                "circularity": compute_circularity_index(mask_np),
                "contrast": qual["contrast"],
                "sharpness": qual["sharpness"],
                "specular_highlights": qual["specular_highlights"]
            }

            for m_name, model in loaded_models.items():
                probs = torch.sigmoid(model(img_b))
                row[f"{m_name}_dice"] = float(dice_coefficient(probs, mask_b).item())
                row[f"{m_name}_iou"] = float(iou_score(probs, mask_b).item())
                row[f"{m_name}_sensitivity"] = float(sensitivity_score(probs, mask_b).item())

            records.append(row)

    df = pd.DataFrame(records)
    df["size_stratum"] = stratify_by_terciles(df["polyp_area_fraction"].tolist(), ("Small", "Medium", "Large"))
    df["circularity_stratum"] = stratify_by_terciles(df["circularity"].tolist(), ("Low", "Medium", "High"))

    csv_path = os.path.join(args.output_dir, "paper1_per_image_metrics.csv")
    df.to_csv(csv_path, index=False)

    desc_stats = compute_descriptive_stats(df, tuple(model_names))
    paired_stats = compute_paired_comparisons(df)
    quality_corr = correlate_quality_with_metrics(df, model_name="segformer")

    size_table = df.groupby("size_stratum")[[f"{m}_dice" for m in model_names]].mean().to_dict()
    circ_table = df.groupby("circularity_stratum")[[f"{m}_dice" for m in model_names]].mean().to_dict()

    results = {
        "n_test_images": len(df),
        "descriptive_statistics": desc_stats,
        "paired_wilcoxon_holm": paired_stats,
        "dice_by_size": size_table,
        "dice_by_circularity": circ_table,
        "image_quality_correlations_segformer": quality_corr
    }

    json_path = os.path.join(args.output_dir, "paper1_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)

    generate_figures(df, desc_stats, os.path.join(args.output_dir, "figures"))
    print(f"Paper 1 evaluation complete. Results saved to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
