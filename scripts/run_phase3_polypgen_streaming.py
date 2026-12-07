"""
Phase 3 Streaming Evaluator (Zero Disk Download):
Streams `halyusuf/PolypGen2.0` directly from HuggingFace Hub (`streaming=True`)
and evaluates all Protocol A models (U-Net, ResUNet++, SegFormer-B0, SegFormer-B2,
SegFormer-B2-Edge, HSNet) on:
1. Multi-Centre Polyp Localization (Box-IoU & Detection Hit Rate across Centers C1-C6)
2. Negative-Frame False Positive Rate (Image-level False Alarm Rate & FP Pixel %)
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from PIL import Image
from datasets import load_dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_model


def load_model(model_name: str, ckpt_dir: str, device: torch.device):
    needs_no_hub = model_name.startswith("segformer") or model_name == "hsnet"
    model = get_model(model_name, pretrained=False if needs_no_hub else True)
    ckpt_path = os.path.join(ckpt_dir, f"best_{model_name}.pth")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def preprocess_pil(img: Image.Image, size=(256, 256)) -> torch.Tensor:
    resized = img.convert("RGB").resize(size, Image.BILINEAR)
    arr = np.array(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def boxes_to_mask(bboxes, orig_w: int, orig_h: int, target_size=(256, 256)) -> np.ndarray:
    """Converts [x1, y1, x2, y2] boxes into a binary 256x256 box-mask."""
    tw, th = target_size
    mask = np.zeros((th, tw), dtype=np.float32)
    sx = tw / max(1, orig_w)
    sy = th / max(1, orig_h)
    for box in bboxes:
        x1, y1, x2, y2 = box
        ix1 = max(0, min(tw, int(round(x1 * sx))))
        iy1 = max(0, min(th, int(round(y1 * sy))))
        ix2 = max(0, min(tw, int(round(x2 * sx))))
        iy2 = max(0, min(th, int(round(y2 * sy))))
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = 1.0
    return mask


def compute_box_metrics(pred_mask: np.ndarray, gt_box_mask: np.ndarray) -> dict:
    """
    Computes:
    - box_recall: fraction of GT box covered by prediction (or hit if >= 0.3)
    - mask_in_box_precision: fraction of predicted pixels falling inside GT box
    - box_iou: IoU between predicted tight bounding box and GT box mask
    """
    pred_bin = (pred_mask > 0.5).astype(np.float32)
    gt_bin = (gt_box_mask > 0.5).astype(np.float32)

    pred_sum = float(pred_bin.sum())
    gt_sum = float(gt_bin.sum())
    inter = float((pred_bin * gt_bin).sum())

    in_box_prec = (inter / pred_sum) if pred_sum > 0 else 0.0
    box_rec = (inter / gt_sum) if gt_sum > 0 else 0.0

    # Tight bounding box of predicted mask
    ys, xs = np.where(pred_bin > 0.5)
    if len(xs) > 0:
        pred_bbox_mask = np.zeros_like(pred_bin)
        pred_bbox_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 1.0
        b_inter = float((pred_bbox_mask * gt_bin).sum())
        b_union = float(((pred_bbox_mask + gt_bin) > 0).sum())
        box_iou = b_inter / max(1.0, b_union)
    else:
        box_iou = 0.0

    detected = 1.0 if (inter > 0 and (box_iou >= 0.3 or in_box_prec >= 0.5)) else 0.0
    return {
        "box_iou": box_iou,
        "in_box_precision": in_box_prec,
        "box_recall": box_rec,
        "detected": detected
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/protocol_a")
    parser.add_argument("--output-dir", type=str, default="reports")
    parser.add_argument("--max-samples", type=int, default=400, help="Max streamed samples across validation+test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    model_names = ["unet", "resunetplusplus", "segformer", "segformer_b2", "segformer_b2_edge", "hsnet"]
    models = {m: load_model(m, args.checkpoint_dir, device) for m in model_names}

    print(f"Streaming halyusuf/PolypGen2.0 (max_samples={args.max_samples})...")
    ds_stream = load_dataset("halyusuf/PolypGen2.0", streaming=True)

    pos_stats = {m: {} for m in model_names}
    neg_stats = {m: {"fp_pixels": [], "false_alarms": []} for m in model_names}

    total_pos = 0
    total_neg = 0
    seen = 0

    for split_name in ["test", "validation", "train"]:
        if split_name not in ds_stream:
            continue
        for item in ds_stream[split_name]:
            if seen >= args.max_samples:
                break
            seen += 1

            img_pil = item["image"]
            w, h = img_pil.size
            label = str(item.get("label", "")).lower()
            bboxes = item.get("objects", {}).get("bbox", [])
            tags = item.get("tags", {}) or {}
            center = str(tags.get("CenterID", "Unknown"))

            img_t = preprocess_pil(img_pil, (256, 256)).to(device)
            is_negative = (label == "negative") or (len(bboxes) == 0)

            if is_negative:
                total_neg += 1
                with torch.no_grad():
                    for m_name, model in models.items():
                        probs = torch.sigmoid(model(img_t)).squeeze().cpu().numpy()
                        pred_bin = (probs >= 0.5).astype(np.float32)
                        fp_frac = float(pred_bin.mean())
                        # False alarm if > 0.5% of image area is falsely predicted as polyp
                        false_alarm = 1.0 if fp_frac > 0.005 else 0.0
                        neg_stats[m_name]["fp_pixels"].append(fp_frac)
                        neg_stats[m_name]["false_alarms"].append(false_alarm)
            else:
                total_pos += 1
                gt_box_mask = boxes_to_mask(bboxes, w, h, (256, 256))
                with torch.no_grad():
                    for m_name, model in models.items():
                        probs = torch.sigmoid(model(img_t)).squeeze().cpu().numpy()
                        bm = compute_box_metrics(probs, gt_box_mask)
                        if center not in pos_stats[m_name]:
                            pos_stats[m_name][center] = []
                        pos_stats[m_name][center].append(bm)
        if seen >= args.max_samples:
            break

    # Aggregate results
    summary = {
        "dataset": "halyusuf/PolypGen2.0 (streaming)",
        "total_streamed": seen,
        "positive_frames": total_pos,
        "negative_frames": total_neg,
        "models": {}
    }

    for m in model_names:
        per_center = {}
        all_pos = []
        for c, items in sorted(pos_stats[m].items()):
            all_pos.extend(items)
            per_center[c] = {
                "n": len(items),
                "mean_box_iou": float(np.mean([x["box_iou"] for x in items])),
                "detection_rate": float(np.mean([x["detected"] for x in items])),
                "in_box_precision": float(np.mean([x["in_box_precision"] for x in items]))
            }

        neg_fp_rate = float(np.mean(neg_stats[m]["false_alarms"])) if neg_stats[m]["false_alarms"] else None
        neg_fp_area = float(np.mean(neg_stats[m]["fp_pixels"])) if neg_stats[m]["fp_pixels"] else None

        summary["models"][m] = {
            "overall_positive_box_iou": float(np.mean([x["box_iou"] for x in all_pos])) if all_pos else 0.0,
            "overall_detection_rate": float(np.mean([x["detected"] for x in all_pos])) if all_pos else 0.0,
            "overall_in_box_precision": float(np.mean([x["in_box_precision"] for x in all_pos])) if all_pos else 0.0,
            "per_center": per_center,
            "negative_false_alarm_rate": neg_fp_rate,
            "negative_mean_fp_area_fraction": neg_fp_area
        }

    out_path = os.path.join(args.output_dir, "phase3_polypgen_streaming_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"Phase 3 streaming evaluation complete! Saved {out_path}")


if __name__ == "__main__":
    main()
