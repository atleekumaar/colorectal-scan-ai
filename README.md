# Colorectal Scan AI: Comparative Evaluation of SegFormer-B0 against U-Net and ResUNet++

> **Authors**: Aishwarya J, Bethanney Janney  
> **Technical Implementation**: Atul Shukla

Modular, reproducible PyTorch implementation for **Paper 1**: *"Transformer-Based Semantic Segmentation of Colorectal Polyps: A Comparative Evaluation of SegFormer-B0 against U-Net and ResUNet++"*.

---

## Benchmarks (Kvasir-SEG, 100 Held-Out Test Images)

| Model Architecture | Parameters | Test Dice (DSC) | Test IoU (mIoU) | Sensitivity |
| :--- | :---: | :---: | :---: | :---: |
| **SegFormer-B0** (Transformer) | **3,714,401** | **0.8927** | **0.8281** | **0.9089** |
| **ResUNet++** (Residual CNN + SE + ASPP) | 48,491,105 | 0.7955 | 0.7119 | 0.8162 |
| **U-Net** (Standard Baseline) | 31,037,633 | 0.7827 | 0.6856 | 0.8410 |

---

## Repository Structure

```
colorectal-scan-ai/
├── configs/
│   └── experiment_config.json        # Hyperparameters, random seed (42), 80/10/10 split
├── data/
│   └── splits/                       # Train / Val / Test (800 / 100 / 100)
├── checkpoints/                      # PyTorch weights (.pth)
├── src/
│   ├── models/                       # UNet, ResUNetPlusPlus, SegFormerB0, get_model
│   ├── data/                         # KvasirSegDataset, reproducible split manager
│   └── evaluation/                   # Dice, IoU, Sensitivity, CombinedLoss, Wilcoxon + Holm
├── scripts/
│   └── evaluate_baselines.py         # Baseline model evaluation script
├── tests/                            # Automated unit tests
└── reports/                          # Evaluation outputs
```

---

## Execution Guide

### 1. Evaluate Baseline Models
```bash
python scripts/evaluate_baselines.py --model-name segformer
```

### 2. Run Test Suite
```bash
python -m pytest tests/ -v
```
