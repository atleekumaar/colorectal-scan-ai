"""
Dataset split management and verification for 80/10/10 train/validation/test splits.
Random seed: 42.
"""

from typing import Dict, List, Tuple
import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split


def create_reproducible_splits(
    image_dir: str,
    mask_dir: str,
    output_dir: str,
    random_seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> Dict[str, pd.DataFrame]:
    """
    Creates reproducible 80/10/10 split across train, validation, and test sets.
    Saves split metadata to CSV and JSON formats in output_dir.
    """
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_files = sorted([f for f in os.listdir(image_dir) if os.path.splitext(f)[1].lower() in valid_exts])
    
    paired_images = []
    paired_masks = []

    for f in image_files:
        img_p = os.path.join(image_dir, f)
        # Check matching mask with same basename
        base_name, _ = os.path.splitext(f)
        mask_candidates = [
            os.path.join(mask_dir, f),
            os.path.join(mask_dir, f"{base_name}.png"),
            os.path.join(mask_dir, f"{base_name}.jpg")
        ]
        found_mask = None
        for cand in mask_candidates:
            if os.path.exists(cand):
                found_mask = cand
                break
        
        if found_mask:
            paired_images.append(img_p)
            paired_masks.append(found_mask)

    total_samples = len(paired_images)
    if total_samples == 0:
        raise ValueError(f"No valid image-mask pairs found between {image_dir} and {mask_dir}")

    # First split: train vs (val + test)
    val_test_ratio = val_ratio + test_ratio
    train_imgs, temp_imgs, train_masks, temp_masks = train_test_split(
        paired_images,
        paired_masks,
        test_size=val_test_ratio,
        random_state=random_seed,
        shuffle=True
    )

    # Second split: val vs test (equal split of the remaining 20%)
    relative_test_ratio = test_ratio / val_test_ratio
    val_imgs, test_imgs, val_masks, test_masks = train_test_split(
        temp_imgs,
        temp_masks,
        test_size=relative_test_ratio,
        random_state=random_seed,
        shuffle=True
    )

    os.makedirs(output_dir, exist_ok=True)

    df_train = pd.DataFrame({"image_path": train_imgs, "mask_path": train_masks, "split": "train"})
    df_val = pd.DataFrame({"image_path": val_imgs, "mask_path": val_masks, "split": "val"})
    df_test = pd.DataFrame({"image_path": test_imgs, "mask_path": test_masks, "split": "test"})

    df_train.to_csv(os.path.join(output_dir, "train_split.csv"), index=False)
    df_val.to_csv(os.path.join(output_dir, "val_split.csv"), index=False)
    df_test.to_csv(os.path.join(output_dir, "test_split.csv"), index=False)

    summary = {
        "random_seed": random_seed,
        "total_samples": total_samples,
        "train_samples": len(df_train),
        "val_samples": len(df_val),
        "test_samples": len(df_test)
    }

    with open(os.path.join(output_dir, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=4)

    return {"train": df_train, "val": df_val, "test": df_test}


def load_split_paths(split_csv_path: str) -> Tuple[List[str], List[str]]:
    """
    Loads image and mask paths from a split CSV file.
    """
    df = pd.read_csv(split_csv_path)
    return df["image_path"].tolist(), df["mask_path"].tolist()

