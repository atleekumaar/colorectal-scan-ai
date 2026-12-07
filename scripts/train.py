"""
Training Script for Paper 1:
Trains U-Net, ResUNet++, and SegFormer-B0 under identical protocol:
- Input size: 256x256
- Batch size: 8
- Optimizer: Adam (lr=1e-4)
- Epochs: 20
- Loss: BCEWithLogitsLoss + Dice Loss
- Seed: 42
- Checkpoint selection: Highest validation Dice score
"""

import os
import sys
import json
import random
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_model
from src.data.dataset import KvasirSegDataset
from src.data.splits import load_split_paths
from src.evaluation.losses import CombinedLoss, BoundaryAwareLoss
from src.evaluation.metrics import dice_coefficient


def set_seed(seed: int = 42):
    """Fixes random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for imgs, masks, _ in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
    return total_loss / max(1, len(loader.dataset))


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, threshold: float = 0.5):
    model.eval()
    total_loss = 0.0
    dice_scores = []
    for imgs, masks, _ in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)

        logits = model(imgs)
        loss = criterion(logits, masks)
        total_loss += loss.item() * imgs.size(0)

        probs = torch.sigmoid(logits)
        batch_dice = dice_coefficient(probs, masks, threshold=threshold).item()
        dice_scores.append(batch_dice)

    avg_loss = total_loss / max(1, len(loader.dataset))
    avg_dice = float(np.mean(dice_scores)) if dice_scores else 0.0
    return avg_loss, avg_dice


def train_model(
    model_name: str,
    train_split: str,
    val_split: str,
    checkpoint_dir: str,
    reports_dir: str,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-4,
    seed: int = 42,
    loss_type: str = "auto",
    device: torch.device = torch.device("cpu")
):
    set_seed(seed)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    train_imgs, train_masks = load_split_paths(train_split)
    val_imgs, val_masks = load_split_paths(val_split)

    train_ds = KvasirSegDataset(train_imgs, train_masks, image_size=(256, 256))
    val_ds = KvasirSegDataset(val_imgs, val_masks, image_size=(256, 256))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=(len(train_ds) % batch_size == 1))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = get_model(model_name).to(device)
    use_boundary = (loss_type == "boundary") or (loss_type == "auto" and "edge" in model_name)
    criterion = BoundaryAwareLoss() if use_boundary else CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_dice = -1.0
    best_epoch = 0
    history = []
    ckpt_path = os.path.join(checkpoint_dir, f"best_{model_name}.pth")

    print(f"\n=== Training {model_name} | epochs={epochs} | batch_size={batch_size} | lr={lr} | device={device} ===")
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_dice = validate_one_epoch(model, val_loader, criterion, device)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice
        })

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_dice={val_dice:.4f}")

    hist_path = os.path.join(reports_dir, f"{model_name}_training_history.csv")
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"Best {model_name} val_dice={best_val_dice:.4f} at epoch {best_epoch}. Saved to {ckpt_path}")
    return {"model": model_name, "best_val_dice": best_val_dice, "best_epoch": best_epoch, "checkpoint": ckpt_path}


def parse_args():
    parser = argparse.ArgumentParser(description="Train Paper 1 segmentation models")
    parser.add_argument(
        "--model-name",
        type=str,
        default="segformer",
        choices=["unet", "resunetplusplus", "segformer", "segformer_b2", "segformer_b2_edge", "segformer_b4", "hsnet", "all"]
    )
    parser.add_argument("--loss", type=str, default="auto", choices=["auto", "combined", "boundary"])
    parser.add_argument("--train-split", type=str, default="data/splits/train_split.csv")
    parser.add_argument("--val-split", type=str, default="data/splits/val_split.csv")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    models_to_train = ["unet", "resunetplusplus", "segformer"] if args.model_name == "all" else [args.model_name]

    summaries = []
    for m_name in models_to_train:
        res = train_model(
            model_name=m_name,
            train_split=args.train_split,
            val_split=args.val_split,
            checkpoint_dir=args.checkpoint_dir,
            reports_dir=args.reports_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            loss_type=args.loss,
            device=device
        )
        summaries.append(res)

    summary_path = os.path.join(args.reports_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summaries, f, indent=4)


if __name__ == "__main__":
    main()
