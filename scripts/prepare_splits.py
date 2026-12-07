"""
Script: Prepare Reproducible 80/10/10 Train/Val/Test Splits for Kvasir-SEG.
Follows Paper 1 protocol with random_seed=42.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.splits import create_reproducible_splits


def parse_args():
    parser = argparse.ArgumentParser(description="Create reproducible 80/10/10 splits for Kvasir-SEG")
    parser.add_argument("--image-dir", type=str, required=True, help="Path to Kvasir-SEG images directory")
    parser.add_argument("--mask-dir", type=str, required=True, help="Path to Kvasir-SEG masks directory")
    parser.add_argument("--output-dir", type=str, default="data/splits", help="Output directory for split CSVs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    return parser.parse_args()


def main():
    args = parse_args()
    splits = create_reproducible_splits(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        output_dir=args.output_dir,
        random_seed=args.seed,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1
    )
    print(f"Splits created in '{args.output_dir}' (seed={args.seed}):")
    for name, df in splits.items():
        print(f"  {name}: {len(df)} samples")


if __name__ == "__main__":
    main()
