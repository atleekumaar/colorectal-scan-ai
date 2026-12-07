"""
Phase 4 Runner: Trustworthy AI Evaluation on REAL Trained Protocol A Checkpoints.
Evaluates Uncertainty, Calibration (with Val-Fitted Temperature Scaling),
Explainability Faithfulness (IG + MoRF/LeRF), and Controlled Optical Robustness.
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import scipy.stats as stats
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_model
from src.data.dataset import KvasirSegDataset
from src.data.splits import load_split_paths
from src.evaluation.metrics import dice_coefficient
from src.trustworthy.uncertainty import (
    compute_pixel_entropy,
    extract_boundary_and_interior,
    tta_predict,
    evaluate_pixel_error_detection,
    compute_selective_prediction
)
from src.trustworthy.calibration import compute_calibration_metrics, TemperatureScaler
from src.trustworthy.explainability import integrated_gradients, evaluate_morf_lerf_aopc
from src.trustworthy.robustness import apply_endoscopic_corruption


def load_model(model_name: str, ckpt_dir: str, device: torch.device):
    needs_no_hub = model_name.startswith("segformer") or model_name == "hsnet"
    model = get_model(model_name, pretrained=False if needs_no_hub else True)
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
def collect_logits_targets(model, ds, device, max_samples=None):
    logits_list, targets_list = [], []
    limit = len(ds) if max_samples is None else min(len(ds), max_samples)
    for i in range(limit):
        img_t, mask_t, _ = ds[i]
        lg = model(img_t.unsqueeze(0).to(device)).cpu()
        logits_list.append(lg)
        targets_list.append(mask_t.unsqueeze(0))
    return torch.cat(logits_list, dim=0), torch.cat(targets_list, dim=0)


@torch.no_grad()
def evaluate_uncertainty_and_calibration(model, ds, scaler: TemperatureScaler, device):
    all_raw_probs, all_cal_probs, all_targets = [], [], []
    all_unc_maps, all_pred_masks = [], []
    img_uncs, img_dices = [], []
    bnd_ents, int_ents, tta_vars = [], [], []

    for i in range(len(ds)):
        img_t, mask_t, _ = ds[i]
        img_b = img_t.unsqueeze(0).to(device)
        mask_b = mask_t.unsqueeze(0).to(device)

        logits = model(img_b)
        raw_prob = torch.sigmoid(logits)
        cal_prob = torch.sigmoid(scaler(logits))
        pred_mask = (raw_prob >= 0.5).float()

        # Shannon entropy + 4-fold TTA variance
        ent_map = compute_pixel_entropy(raw_prob)
        _, tta_var = tta_predict(model, img_b)

        bnd_m, int_m = extract_boundary_and_interior(pred_mask)
        if bnd_m.sum() > 0:
            bnd_ents.append(float((ent_map * bnd_m).sum().item() / bnd_m.sum().item()))
        if int_m.sum() > 0:
            int_ents.append(float((ent_map * int_m).sum().item() / int_m.sum().item()))

        tta_vars.append(float(tta_var.mean().item()))
        img_uncs.append(float(ent_map.mean().item()))
        img_dices.append(float(dice_coefficient(raw_prob, mask_b).item()))

        all_raw_probs.append(raw_prob.cpu().numpy())
        all_cal_probs.append(cal_prob.cpu().numpy())
        all_targets.append(mask_b.cpu().numpy())
        all_unc_maps.append(ent_map.cpu().numpy())
        all_pred_masks.append(pred_mask.cpu().numpy())

    raw_p = np.concatenate(all_raw_probs, axis=0)
    cal_p = np.concatenate(all_cal_probs, axis=0)
    tgts = np.concatenate(all_targets, axis=0)
    unc_m = np.concatenate(all_unc_maps, axis=0)
    prd_m = np.concatenate(all_pred_masks, axis=0)

    pre_cal = compute_calibration_metrics(raw_p, tgts)
    post_cal = compute_calibration_metrics(cal_p, tgts)
    err_det = evaluate_pixel_error_detection(unc_m, prd_m, tgts)
    sel_pred = compute_selective_prediction(img_uncs, img_dices)

    # Paired Wilcoxon: boundary entropy > interior entropy
    min_len = min(len(bnd_ents), len(int_ents))
    bnd_p = float(stats.wilcoxon(bnd_ents[:min_len], int_ents[:min_len], alternative="greater").pvalue) if min_len >= 10 else 1.0

    return {
        "pre_calibration": pre_cal,
        "post_calibration": post_cal,
        "ece_reduction_pct": float((pre_cal["ece"] - post_cal["ece"]) / max(1e-7, pre_cal["ece"]) * 100.0),
        "mean_entropy": float(np.mean(img_uncs)),
        "boundary_entropy": float(np.mean(bnd_ents)) if bnd_ents else 0.0,
        "interior_entropy": float(np.mean(int_ents)) if int_ents else 0.0,
        "boundary_vs_interior_p": bnd_p,
        "mean_tta_variance": float(np.mean(tta_vars)),
        "error_detection": err_det,
        "selective_prediction": sel_pred
    }


def evaluate_explainability(models_dict, ds, device, n_samples=20):
    results = {}
    for m_name, model in models_dict.items():
        morf_list, lerf_list = [], []
        for i in range(min(n_samples, len(ds))):
            img_t, mask_t, _ = ds[i]
            img_b = img_t.unsqueeze(0).to(device)
            mask_b = mask_t.unsqueeze(0).to(device)
            attr = integrated_gradients(model, img_b, target_mask=mask_b, steps=12)
            res = evaluate_morf_lerf_aopc(model, img_b, attr, mask_b, steps=5)
            morf_list.append(res["morf_aopc"])
            lerf_list.append(res["lerf_aopc"])

        stat, p_val = stats.wilcoxon(morf_list, lerf_list, alternative="greater")
        results[m_name] = {
            "n_samples": len(morf_list),
            "mean_morf_aopc": float(np.mean(morf_list)),
            "mean_lerf_aopc": float(np.mean(lerf_list)),
            "faithfulness_gap": float(np.mean(morf_list) - np.mean(lerf_list)),
            "wilcoxon_stat": float(stat),
            "p_value": float(p_val)
        }
    return results


@torch.no_grad()
def evaluate_robustness(models_dict, ds, device):
    corruptions = [
        "gaussian_blur",
        "contrast_attenuation",
        "brightness_shift",
        "gaussian_noise",
        "specular_highlights",
        "jpeg_compression"
    ]
    severities = [1, 3, 5]
    rows = []

    # Clean baselines
    clean_dices = {}
    for m_name, model in models_dict.items():
        d_list = []
        for i in range(len(ds)):
            img_t, mask_t, _ = ds[i]
            probs = torch.sigmoid(model(img_t.unsqueeze(0).to(device)))
            d_list.append(float(dice_coefficient(probs, mask_t.unsqueeze(0).to(device)).item()))
        clean_dices[m_name] = float(np.mean(d_list))
        rows.append({"model": m_name, "corruption": "clean", "severity": 0, "dice": clean_dices[m_name], "retention": 1.0})

    for c_name in corruptions:
        for sev in severities:
            corrupted_imgs = [apply_endoscopic_corruption(ds[i][0], c_name, sev) for i in range(len(ds))]
            for m_name, model in models_dict.items():
                d_list = []
                for i in range(len(ds)):
                    probs = torch.sigmoid(model(corrupted_imgs[i].unsqueeze(0).to(device)))
                    d_list.append(float(dice_coefficient(probs, ds[i][1].unsqueeze(0).to(device)).item()))
                mean_d = float(np.mean(d_list))
                rows.append({
                    "model": m_name,
                    "corruption": c_name,
                    "severity": sev,
                    "dice": mean_d,
                    "retention": mean_d / max(1e-6, clean_dices[m_name])
                })
    return pd.DataFrame(rows)


def generate_phase4_figures(summary, df_rob, best_model, ds_kvasir, device, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    models = ["unet", "resunetplusplus", "segformer", "segformer_b2", "segformer_b2_edge", "hsnet"]
    labels = ["U-Net", "ResUNet++", "SegFormer-B0", "SegFormer-B2", "SegFormer-B2-Edge", "HSNet"]

    # Fig 7: Calibration (Pre/Post ECE on ETIS OOD) + Risk-Coverage
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pre_ece = [summary["calibration_uncertainty"]["ETIS-Larib (196)"][m]["pre_calibration"]["ece"] for m in models]
    post_ece = [summary["calibration_uncertainty"]["ETIS-Larib (196)"][m]["post_calibration"]["ece"] for m in models]
    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w / 2, pre_ece, w, label="Pre-Calibration ECE")
    axes[0].bar(x + w / 2, post_ece, w, label="Post-Temp Scaling ECE")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Expected Calibration Error (ECE ↓)")
    axes[0].set_title("OOD Calibration on ETIS-LaribPolypDB (n=196)")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    for m, lbl in zip(models, labels):
        sp = summary["calibration_uncertainty"]["ETIS-Larib (196)"][m]["selective_prediction"]
        axes[1].plot(sp["coverages"], sp["selective_risks"], marker="o", label=f"{lbl} (AURC={sp['aurc']:.3f})")
    axes[1].set_xlabel("Coverage Fraction")
    axes[1].set_ylabel("Selective Risk (1 - Dice ↓)")
    axes[1].set_title("OOD Selective Prediction Risk-Coverage (ETIS-Larib)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig7_calibration_and_uncertainty.png"), dpi=300)
    plt.close()

    # Fig 8: Controlled Optical Robustness (Mean Retention across 6 Corruptions)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for m, lbl in zip(models, labels):
        sub = df_rob[df_rob["model"] == m]
        sevs = [0, 1, 3, 5]
        rets = [sub[sub["severity"] == s]["retention"].mean() * 100.0 for s in sevs]
        ax.plot(sevs, rets, marker="s", linewidth=2, label=lbl)
    ax.set_xticks([0, 1, 3, 5])
    ax.set_xticklabels(["Clean", "Severity 1", "Severity 3", "Severity 5"])
    ax.set_ylabel("Mean Dice Retention (%)")
    ax.set_title("Controlled Optical Stress-Testing Across 6 Endoscopic Corruptions")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig8_robustness_degradation.png"), dpi=300)
    plt.close()

    # Fig 9: Explainability & Entropy Panel (2 representative Kvasir images on SegFormer-B2-Edge)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    titles = ["Input Image", "Ground Truth", "Prediction", "Integrated Gradients", "Shannon Entropy"]
    for row_idx in range(2):
        img_t, mask_t, _ = ds_kvasir[row_idx * 10]
        img_b = img_t.unsqueeze(0).to(device)
        mask_b = mask_t.unsqueeze(0).to(device)
        with torch.no_grad():
            prob = torch.sigmoid(best_model(img_b))
            ent = compute_pixel_entropy(prob).squeeze().cpu().numpy()
            pred = (prob.squeeze().cpu().numpy() >= 0.5).astype(np.float32)
        attr = integrated_gradients(best_model, img_b, target_mask=mask_b, steps=12).squeeze().cpu().numpy()
        panels = [img_t.permute(1, 2, 0).numpy(), mask_t.squeeze(0).numpy(), pred, attr, ent]
        cmaps = [None, "gray", "gray", "inferno", "magma"]
        for c_idx in range(5):
            ax = axes[row_idx, c_idx]
            if cmaps[c_idx]:
                ax.imshow(panels[c_idx], cmap=cmaps[c_idx])
            else:
                ax.imshow(panels[c_idx])
            if row_idx == 0:
                ax.set_title(titles[c_idx], fontweight="bold", fontsize=10)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig9_explainability_panels.png"), dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/protocol_a")
    parser.add_argument("--output-dir", type=str, default="reports")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    fig_dir = os.path.join(args.output_dir, "figures")

    model_names = ["unet", "resunetplusplus", "segformer", "segformer_b2", "segformer_b2_edge", "hsnet"]
    models = {m: load_model(m, args.checkpoint_dir, device) for m in model_names}

    # Datasets
    v_i, v_m = load_split_paths("data/splits_protocol_a/val_split.csv")
    k_i, k_m = load_split_paths("data/splits_protocol_a/test_kvasir_100.csv")
    ds_val = KvasirSegDataset(v_i, v_m, image_size=(256, 256))
    ds_kvasir = KvasirSegDataset(k_i, k_m, image_size=(256, 256))
    ds_etis = load_folder_ds("data/ETIS-LaribPolypDB/images", "data/ETIS-LaribPolypDB/masks")

    # 1. Fit Temperature Scaling on validation set (zero test leakage)
    print("1. Fitting validation Temperature Scaling...")
    scalers = {}
    fitted_temps = {}
    for m_name, model in models.items():
        val_logits, val_targets = collect_logits_targets(model, ds_val, device)
        scaler = TemperatureScaler()
        opt_t = scaler.fit(val_logits, val_targets)
        scalers[m_name] = scaler.to(device)
        fitted_temps[m_name] = opt_t
        print(f"   {m_name}: T = {opt_t:.4f}")

    # 2. Calibration & Uncertainty on Kvasir (In-Domain) and ETIS-Larib (OOD)
    print("2. Evaluating Calibration & Uncertainty (Kvasir + ETIS-Larib)...")
    cal_unc = {"Kvasir-SEG (100)": {}, "ETIS-Larib (196)": {}}
    for m_name, model in models.items():
        cal_unc["Kvasir-SEG (100)"][m_name] = evaluate_uncertainty_and_calibration(model, ds_kvasir, scalers[m_name], device)
        cal_unc["ETIS-Larib (196)"][m_name] = evaluate_uncertainty_and_calibration(model, ds_etis, scalers[m_name], device)

    # 3. Explainability Faithfulness (Integrated Gradients + MoRF/LeRF)
    print("3. Evaluating Explainability Faithfulness (n=20)...")
    exp_models = {k: models[k] for k in ["unet", "segformer", "segformer_b2", "segformer_b2_edge", "hsnet"]}
    exp_res = evaluate_explainability(exp_models, ds_kvasir, device, n_samples=20)

    # 4. Controlled Optical Robustness
    print("4. Running Controlled Optical Stress-Testing (6 corruptions x 3 severities)...")
    df_rob = evaluate_robustness(models, ds_kvasir, device)
    df_rob.to_csv(os.path.join(args.output_dir, "phase4_robustness_results.csv"), index=False)

    rob_summary = {}
    for m_name in model_names:
        sub = df_rob[df_rob["model"] == m_name]
        rob_summary[m_name] = {
            "clean_dice": float(sub[sub["severity"] == 0]["dice"].values[0]),
            "mean_sev1_retention": float(sub[sub["severity"] == 1]["retention"].mean()),
            "mean_sev3_retention": float(sub[sub["severity"] == 3]["retention"].mean()),
            "mean_sev5_retention": float(sub[sub["severity"] == 5]["retention"].mean())
        }

    summary = {
        "fitted_temperatures": fitted_temps,
        "calibration_uncertainty": cal_unc,
        "explainability_faithfulness": exp_res,
        "robustness_summary": rob_summary
    }
    json_path = os.path.join(args.output_dir, "phase4_trustworthy_results.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=4)

    generate_phase4_figures(summary, df_rob, models["segformer_b2_edge"], ds_kvasir, device, fig_dir)
    print(f"Phase 4 Trustworthy AI suite complete! Saved {json_path}")


if __name__ == "__main__":
    main()
