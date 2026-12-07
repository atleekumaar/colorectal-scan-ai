"""
Prepares Protocol A (PraNet / HSNet Standard) Splits:
- Kvasir-SEG: 900 train pool (800 train + 100 val from Protocol B) + 100 test (same frozen test_split.csv)
- CVC-ClinicDB: 550 train pool + 62 test (seed=42)
- Combined 1,450 training pool is split 90/10 into 1,305 train + 145 val (seed=42) for zero-leakage checkpoint selection.
"""

import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    out_dir = "data/splits_protocol_a"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Kvasir-SEG: use existing train (800) + val (100) = 900; keep test (100) identical
    df_k_train = pd.read_csv("data/splits/train_split.csv")
    df_k_val = pd.read_csv("data/splits/val_split.csv")
    df_k_test = pd.read_csv("data/splits/test_split.csv")
    df_k_900 = pd.concat([df_k_train, df_k_val], ignore_index=True)

    # 2. CVC-ClinicDB: 550 train + 62 test (seed=42)
    cvc_img_dir = "data/CVC-ClinicDB/images"
    cvc_mask_dir = "data/CVC-ClinicDB/masks"
    cvc_files = sorted([f for f in os.listdir(cvc_img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    cvc_imgs = [os.path.join(cvc_img_dir, f) for f in cvc_files]
    cvc_masks = [os.path.join(cvc_mask_dir, f) for f in cvc_files]
    assert len(cvc_imgs) == 612, f"Expected 612 CVC-ClinicDB images, found {len(cvc_imgs)}"

    c_train_i, c_test_i, c_train_m, c_test_m = train_test_split(
        cvc_imgs, cvc_masks, test_size=62, random_state=42, shuffle=True
    )
    df_c_550 = pd.DataFrame({"image_path": c_train_i, "mask_path": c_train_m, "split": "train"})
    df_c_62 = pd.DataFrame({"image_path": c_test_i, "mask_path": c_test_m, "split": "test"})

    # 3. Combine 900 + 550 = 1,450, then split 1305 train / 145 val
    df_pool = pd.concat([df_k_900[["image_path", "mask_path"]], df_c_550[["image_path", "mask_path"]]], ignore_index=True)
    p_train_i, p_val_i, p_train_m, p_val_m = train_test_split(
        df_pool["image_path"].tolist(),
        df_pool["mask_path"].tolist(),
        test_size=145,
        random_state=42,
        shuffle=True
    )

    df_train = pd.DataFrame({"image_path": p_train_i, "mask_path": p_train_m, "split": "train"})
    df_val = pd.DataFrame({"image_path": p_val_i, "mask_path": p_val_m, "split": "val"})

    df_train.to_csv(os.path.join(out_dir, "train_split.csv"), index=False)
    df_val.to_csv(os.path.join(out_dir, "val_split.csv"), index=False)
    df_k_test.to_csv(os.path.join(out_dir, "test_kvasir_100.csv"), index=False)
    df_c_62.to_csv(os.path.join(out_dir, "test_cvc_62.csv"), index=False)

    summary = {
        "protocol": "Protocol A (PraNet / HSNet Standard)",
        "seed": 42,
        "train_samples": len(df_train),
        "val_samples": len(df_val),
        "total_train_pool": len(df_pool),
        "test_kvasir": len(df_k_test),
        "test_cvc_clinicdb": len(df_c_62)
    }
    with open(os.path.join(out_dir, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=4)

    print("Protocol A splits created:", summary)


if __name__ == "__main__":
    main()
