"""
Option 2 Extension Runner (5 Models x 3 Datasets):
1. Architecture Scaling & Hybrid Baseline: Compares U-Net, ResUNet++, SegFormer-B0,
   SegFormer-B2, and HSNet on Kvasir-SEG (in-domain, n=100) including parameter count
   and RTX 4050 GPU latency/FPS.
2. External Cross-Centre Validation: Evaluates all 5 trained models zero-shot on:
   - CVC-ClinicDB (n=612)
   - ETIS-LaribPolypDB (n=196)
   Computes Dice, IoU, Sensitivity, domain drop (%), and paired Wilcoxon + Holm-Bonferroni stats.
"""

import os
import sys
import time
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
from src.evaluation.hypothesis_testing import test_h1_segmentation_superiority, holm_bonferroni_correction


def load_trained_model(model_name: str, ckpt_dir: str, device: torch.device):
    needs_no_hub = model_name.startswith("segformer") or model_name == "hsnet"
    model = get_model(model_name, pretrained=False if needs_no_hub else True)
    ckpt_path = os.path.join(ckpt_dir, f"best_{model_name}.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def benchmark_latency_fps(model: torch.nn.Module, device: torch.device, warmup: int = 10, runs: int = 50):
    x = torch.randn(1, 3, 256, 256, device=device)
    for _ in range(warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ms_per_img = (elapsed / runs) * 1000.0
    fps = runs / elapsed
    return float(ms_per_img), float(fps)


@torch.no_grad()
def evaluate_dataset(models: dict, dataset: KvasirSegDataset, device: torch.device):
    records = []
    for idx in range(len(dataset)):
        img_t, mask_t, fname = dataset[idx]
        img_b = img_t.unsqueeze(0).to(device)
        mask_b = mask_t.unsqueeze(0).to(device)
        row = {"image_name": fname}
        for m_name, model in models.items():
            probs = torch.sigmoid(model(img_b))
            row[f"{m_name}_dice"] = float(dice_coefficient(probs, mask_b).item())
            row[f"{m_name}_iou"] = float(iou_score(probs, mask_b).item())
            row[f"{m_name}_sensitivity"] = float(sensitivity_score(probs, mask_b).item())
        records.append(row)
    return pd.DataFrame(records)


def load_external_folder(img_dir: str, mask_dir: str):
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = sorted([f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in valid_exts])
    img_paths = [os.path.join(img_dir, f) for f in files]
    mask_paths = [os.path.join(mask_dir, f) for f in files]
    return KvasirSegDataset(img_paths, mask_paths, image_size=(256, 256))


def parse_args():
    parser = argparse.ArgumentParser(description="Run Option 2 Architecture Scaling + External Validation")
    parser.add_argument("--kvasir-test-split", type=str, default="data/splits/test_split.csv")
    parser.add_argument("--cvc-img-dir", type=str, default="data/CVC-ClinicDB/images")
    parser.add_argument("--cvc-mask-dir", type=str, default="data/CVC-ClinicDB/masks")
    parser.add_argument("--etis-img-dir", type=str, default="data/ETIS-LaribPolypDB/images")
    parser.add_argument("--etis-mask-dir", type=str, default="data/ETIS-LaribPolypDB/masks")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--output-dir", type=str, default="reports")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    model_names = ["unet", "resunetplusplus", "segformer", "segformer_b2", "hsnet"]
    models = {m: load_trained_model(m, args.checkpoint_dir, device) for m in model_names}

    # 1. Efficiency & Latency
    efficiency = {}
    for m_name, model in models.items():
        params = sum(p.numel() for p in model.parameters())
        ms, fps = benchmark_latency_fps(model, device)
        efficiency[m_name] = {"params": int(params), "latency_ms": ms, "fps": fps}

    # 2. In-domain Kvasir-SEG test evaluation
    k_imgs, k_masks = load_split_paths(args.kvasir_test_split)
    kvasir_ds = KvasirSegDataset(k_imgs, k_masks, image_size=(256, 256))
    df_kvasir = evaluate_dataset(models, kvasir_ds, device)
    df_kvasir.to_csv(os.path.join(args.output_dir, "option2_kvasir_per_image.csv"), index=False)

    # 3. External Zero-Shot CVC-ClinicDB evaluation
    cvc_ds = load_external_folder(args.cvc_img_dir, args.cvc_mask_dir)
    df_cvc = evaluate_dataset(models, cvc_ds, device)
    df_cvc.to_csv(os.path.join(args.output_dir, "option2_cvc_per_image.csv"), index=False)

    # 4. External Zero-Shot ETIS-LaribPolypDB evaluation
    etis_ds = load_external_folder(args.etis_img_dir, args.etis_mask_dir)
    df_etis = evaluate_dataset(models, etis_ds, device)
    df_etis.to_csv(os.path.join(args.output_dir, "option2_etis_per_image.csv"), index=False)

    # Summary Table
    summary_rows = []
    for m in model_names:
        k_dice = float(df_kvasir[f"{m}_dice"].mean())
        k_iou = float(df_kvasir[f"{m}_iou"].mean())
        c_dice = float(df_cvc[f"{m}_dice"].mean())
        c_iou = float(df_cvc[f"{m}_iou"].mean())
        e_dice = float(df_etis[f"{m}_dice"].mean())
        e_iou = float(df_etis[f"{m}_iou"].mean())
        cvc_drop = ((c_dice - k_dice) / max(1e-6, k_dice)) * 100.0
        etis_drop = ((e_dice - k_dice) / max(1e-6, k_dice)) * 100.0
        summary_rows.append({
            "model": m,
            "params": efficiency[m]["params"],
            "latency_ms": efficiency[m]["latency_ms"],
            "fps": efficiency[m]["fps"],
            "kvasir_dice": k_dice,
            "kvasir_iou": k_iou,
            "cvc_dice": c_dice,
            "cvc_iou": c_iou,
            "cvc_drop_pct": float(cvc_drop),
            "etis_dice": e_dice,
            "etis_iou": e_iou,
            "etis_drop_pct": float(etis_drop)
        })

    # Paired Wilcoxon on ETIS-LaribPolypDB & CVC-ClinicDB
    paired_stats = {}
    p_vals = {}
    for ds_name, df_ext in [("cvc", df_cvc), ("etis", df_etis)]:
        for sf in ["segformer", "segformer_b2"]:
            for base in ["unet", "resunetplusplus", "hsnet"]:
                key = f"{sf}_vs_{base}_{ds_name}_dice"
                res = test_h1_segmentation_superiority(
                    df_ext[f"{sf}_dice"].tolist(),
                    df_ext[f"{base}_dice"].tolist(),
                    metric_name="dice"
                )
                paired_stats[key] = res
                p_vals[key] = res["p_value"]

    holm = holm_bonferroni_correction(p_vals, alpha=0.05)
    for k in paired_stats:
        paired_stats[k]["holm_significant"] = holm[k]["statistically_significant"]
        paired_stats[k]["holm_threshold_alpha"] = holm[k]["threshold_alpha"]

    out = {
        "kvasir_test_n": len(df_kvasir),
        "cvc_clinicdb_n": len(df_cvc),
        "etis_larib_n": len(df_etis),
        "model_summary": summary_rows,
        "paired_external_wilcoxon_holm": paired_stats
    }
    json_path = os.path.join(args.output_dir, "option2_results.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=4)

    # Generate 3-dataset comparison bar chart
    labels = ["U-Net", "ResUNet++", "HSNet", "SegFormer-B0", "SegFormer-B2"]
    order = ["unet", "resunetplusplus", "hsnet", "segformer", "segformer_b2"]
    row_map = {r["model"]: r for r in summary_rows}
    k_vals = [row_map[m]["kvasir_dice"] for m in order]
    c_vals = [row_map[m]["cvc_dice"] for m in order]
    e_vals = [row_map[m]["etis_dice"] for m in order]

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(x - width, k_vals, width, label=f"Kvasir-SEG (In-Domain, n={len(df_kvasir)})")
    ax.bar(x, c_vals, width, label=f"CVC-ClinicDB (External, n={len(df_cvc)})")
    ax.bar(x + width, e_vals, width, label=f"ETIS-LaribPolypDB (External, n={len(df_etis)})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean Dice Score")
    ax.set_title("5-Model Architecture Scaling & Multi-Centre Zero-Shot Generalisation")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    fig_path = os.path.join(fig_dir, "fig6_scaling_and_external_validation.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()

    print(f"Option 2 (5 models x 3 datasets) complete! Saved {json_path} and {fig_path}")


if __name__ == "__main__":
    main()
