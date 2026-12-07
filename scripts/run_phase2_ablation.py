"""
Phase 2 Ablation Runner:
Compares Vanilla SegFormer-B2 vs Boundary-Refined SegFormer-B2-Edge (and HSNet)
across all 4 Protocol A datasets (Kvasir-100, CVC-62, ColonDB-380, ETIS-196)
using Dice, IoU, Sensitivity, and Boundary F1-Score, with paired Wilcoxon tests.
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_model
from src.data.dataset import KvasirSegDataset
from src.data.splits import load_split_paths
from src.evaluation.metrics import dice_coefficient, iou_score, sensitivity_score, boundary_f1_score
from src.evaluation.hypothesis_testing import test_h1_segmentation_superiority, holm_bonferroni_correction


def load_model(model_name: str, ckpt_dir: str, device: torch.device):
    model = get_model(model_name, pretrained=False)
    ckpt_path = os.path.join(ckpt_dir, f"best_{model_name}.pth")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_folder_ds(img_dir: str, mask_dir: str):
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = sorted([f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in valid_exts])
    return KvasirSegDataset(
        [os.path.join(img_dir, f) for f in files],
        [os.path.join(mask_dir, f) for f in files],
        image_size=(256, 256)
    )


@torch.no_grad()
def evaluate_ablation_ds(models: dict, ds: KvasirSegDataset, device: torch.device):
    records = []
    for idx in range(len(ds)):
        img_t, mask_t, fname = ds[idx]
        img_b = img_t.unsqueeze(0).to(device)
        mask_b = mask_t.unsqueeze(0).to(device)
        row = {"image_name": fname}
        for m_name, model in models.items():
            probs = torch.sigmoid(model(img_b))
            row[f"{m_name}_dice"] = float(dice_coefficient(probs, mask_b).item())
            row[f"{m_name}_iou"] = float(iou_score(probs, mask_b).item())
            row[f"{m_name}_sensitivity"] = float(sensitivity_score(probs, mask_b).item())
            row[f"{m_name}_bf1"] = float(boundary_f1_score(probs, mask_b).item())
        records.append(row)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/protocol_a")
    parser.add_argument("--output-dir", type=str, default="reports")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    model_names = ["segformer_b2", "segformer_b2_edge", "hsnet"]
    models = {m: load_model(m, args.checkpoint_dir, device) for m in model_names}
    param_counts = {m: int(sum(p.numel() for p in mod.parameters())) for m, mod in models.items()}

    k_i, k_m = load_split_paths("data/splits_protocol_a/test_kvasir_100.csv")
    c_i, c_m = load_split_paths("data/splits_protocol_a/test_cvc_62.csv")
    datasets = {
        "Kvasir-SEG (100)": KvasirSegDataset(k_i, k_m, image_size=(256, 256)),
        "CVC-ClinicDB (62)": KvasirSegDataset(c_i, c_m, image_size=(256, 256)),
        "CVC-ColonDB (380)": load_folder_ds("data/CVC-ColonDB/images", "data/CVC-ColonDB/masks"),
        "ETIS-LaribPolypDB (196)": load_folder_ds("data/ETIS-LaribPolypDB/images", "data/ETIS-LaribPolypDB/masks")
    }

    summary = {"params": param_counts, "datasets": {}}
    p_vals_bf1 = {}
    p_vals_dice = {}

    for ds_name, ds in datasets.items():
        df = evaluate_ablation_ds(models, ds, device)
        ds_summary = {}
        for m in model_names:
            ds_summary[m] = {
                "dice": float(df[f"{m}_dice"].mean()),
                "iou": float(df[f"{m}_iou"].mean()),
                "sensitivity": float(df[f"{m}_sensitivity"].mean()),
                "boundary_f1": float(df[f"{m}_bf1"].mean())
            }
        # Paired Wilcoxon: segformer_b2_edge vs vanilla segformer_b2
        res_dice = test_h1_segmentation_superiority(
            df["segformer_b2_edge_dice"].tolist(),
            df["segformer_b2_dice"].tolist(),
            metric_name="dice"
        )
        res_bf1 = test_h1_segmentation_superiority(
            df["segformer_b2_edge_bf1"].tolist(),
            df["segformer_b2_bf1"].tolist(),
            metric_name="boundary_f1"
        )
        p_vals_dice[ds_name] = res_dice["p_value"]
        p_vals_bf1[ds_name] = res_bf1["p_value"]

        summary["datasets"][ds_name] = {
            "n": len(df),
            "metrics": ds_summary,
            "edge_vs_vanilla_dice": res_dice,
            "edge_vs_vanilla_bf1": res_bf1
        }
        print(f"Ablation {ds_name}: B2_Dice={ds_summary['segformer_b2']['dice']:.4f}, Edge_Dice={ds_summary['segformer_b2_edge']['dice']:.4f}, B2_BF1={ds_summary['segformer_b2']['boundary_f1']:.4f}, Edge_BF1={ds_summary['segformer_b2_edge']['boundary_f1']:.4f}")

    summary["holm_dice"] = holm_bonferroni_correction(p_vals_dice)
    summary["holm_bf1"] = holm_bonferroni_correction(p_vals_bf1)

    out_path = os.path.join(args.output_dir, "phase2_ablation_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"Phase 2 ablation saved to {out_path}")


if __name__ == "__main__":
    main()

