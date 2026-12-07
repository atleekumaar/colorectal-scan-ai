"""
Evaluates Protocol B (all 5 models on CVC-ColonDB n=380) and Protocol A
(all 5 models trained on 1,450 pool and tested on Kvasir-100, CVC-62, ColonDB-380, ETIS-196).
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
from src.evaluation.metrics import dice_coefficient, iou_score, sensitivity_score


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
def evaluate_ds(models: dict, dataset: KvasirSegDataset, device: torch.device):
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


def load_folder_ds(img_dir: str, mask_dir: str):
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = sorted([f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in valid_exts])
    return KvasirSegDataset(
        [os.path.join(img_dir, f) for f in files],
        [os.path.join(mask_dir, f) for f in files],
        image_size=(256, 256)
    )


def summarize_df(df: pd.DataFrame, model_names: list):
    out = {}
    for m in model_names:
        out[m] = {
            "dice": float(df[f"{m}_dice"].mean()),
            "iou": float(df[f"{m}_iou"].mean()),
            "sensitivity": float(df[f"{m}_sensitivity"].mean())
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["protocol_b_colondb", "protocol_a_all"])
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--output-dir", type=str, default="reports")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    model_names = ["unet", "resunetplusplus", "segformer", "segformer_b2", "hsnet"]
    models = {m: load_trained_model(m, args.checkpoint_dir, device) for m in model_names}

    if args.mode == "protocol_b_colondb":
        ds_colon = load_folder_ds("data/CVC-ColonDB/images", "data/CVC-ColonDB/masks")
        df_colon = evaluate_ds(models, ds_colon, device)
        df_colon.to_csv(os.path.join(args.output_dir, "protocol_b_colondb_per_image.csv"), index=False)
        res = {"dataset": "CVC-ColonDB", "n": len(df_colon), "summary": summarize_df(df_colon, model_names)}
        with open(os.path.join(args.output_dir, "protocol_b_colondb_results.json"), "w") as f:
            json.dump(res, f, indent=4)
        print("Protocol B CVC-ColonDB complete:", res["summary"])

    elif args.mode == "protocol_a_all":
        k_i, k_m = load_split_paths("data/splits_protocol_a/test_kvasir_100.csv")
        c_i, c_m = load_split_paths("data/splits_protocol_a/test_cvc_62.csv")
        datasets = {
            "Kvasir-SEG (100)": KvasirSegDataset(k_i, k_m, image_size=(256, 256)),
            "CVC-ClinicDB (62)": KvasirSegDataset(c_i, c_m, image_size=(256, 256)),
            "CVC-ColonDB (380)": load_folder_ds("data/CVC-ColonDB/images", "data/CVC-ColonDB/masks"),
            "ETIS-LaribPolypDB (196)": load_folder_ds("data/ETIS-LaribPolypDB/images", "data/ETIS-LaribPolypDB/masks")
        }
        all_res = {}
        for ds_name, ds in datasets.items():
            df = evaluate_ds(models, ds, device)
            slug = ds_name.split(" ")[0].lower().replace("-", "_")
            df.to_csv(os.path.join(args.output_dir, f"protocol_a_{slug}_per_image.csv"), index=False)
            all_res[ds_name] = {"n": len(df), "summary": summarize_df(df, model_names)}
            print(f"Protocol A {ds_name} complete.")

        with open(os.path.join(args.output_dir, "protocol_a_results.json"), "w") as f:
            json.dump(all_res, f, indent=4)
        print("Protocol A evaluation complete! Saved reports/protocol_a_results.json")


if __name__ == "__main__":
    main()
