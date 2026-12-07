# PolypScope-AI: Multi-Centre & Trustworthy Colorectal Polyp Segmentation

> **Authors**: Aishwarya J, Bethanney Janney  
> **Technical Implementation**: Atul Shukla  
> **Repository**: [`colorectal-scan-ai`](https://github.com/atleekumaar/colorectal-scan-ai)

A modular, reproducible PyTorch research suite for **colorectal polyp semantic segmentation**, **architecture scaling**, **cross-centre out-of-distribution (OOD) validation**, and **trustworthy medical AI evaluation** (calibration, predictive uncertainty, explainability, and controlled robustness).

---

## Architectures & Models Implemented

All models are unified under [`src/models/__init__.py`](src/models/__init__.py) via `get_model(model_name)`:

| Model Key | Architecture Class | Family / Backbone | Parameters | Role |
| :--- | :--- | :--- | :---: | :--- |
| `unet` | `UNet` | Standard CNN Encoder-Decoder | `31,037,633` | CNN baseline |
| `resunetplusplus` | `ResUNetPlusPlus` | Residual CNN + SE + ASPP + Attention | `48,480,865` | Advanced CNN baseline |
| `segformer` | `SegFormerB0` | Hierarchical ViT (`nvidia/mit-b0`) + All-MLP | `3,714,401` | Lightweight Transformer (Paper 1) |
| `segformer_b2` | `SegFormerB2` | Hierarchical ViT (`nvidia/mit-b2`) + All-MLP | `27,347,393` | Scaled Transformer (param-matched) |
| `segformer_b2_edge` | `SegFormerB2Boundary` | Boundary-aware `SegFormer-B2` | `27,419,682` | Boundary ablation variant |
| `segformer_b4` | `SegFormerB4` | Hierarchical ViT (`nvidia/mit-b4`) | `~64.1M` | Large Transformer variant |
| `hsnet` | `HSNet` | Hybrid Dual-Branch (`PVTv2-b2` + CNN) | `29,257,010` | Hybrid Transformer-CNN baseline |

---

## Datasets Evaluated

| Dataset | Source / Provenance | Samples Used | Evaluation Role |
| :--- | :--- | :---: | :--- |
| **Kvasir-SEG** | Vestre Viken Hospital Trust, Norway | `1,000` (`800 / 100 / 100` split, `seed=42`) | In-domain training, validation & test |
| **CVC-ClinicDB** | Hospital Clínic, Barcelona, Spain | `612` total (`62` in Protocol A; `612` in Option 2 zero-shot) | Cross-centre external validation |
| **CVC-ColonDB** | Machine Vision Group, Barcelona, Spain | `380` | External OOD generalization |
| **ETIS-LaribPolypDB** | Lariboisière Hospital, Paris, France | `196` | External hard / diminutive polyp test |
| **PolypGen2.0** | Multi-centre (`C1`–`C6`, `halyusuf/PolypGen2.0`) | `400` streamed frames (`366` pos / `34` neg) | Multi-centre streaming box-IoU & detection |

---

## Key Verified Results

### 1. Paper 1 Reproduction (`Kvasir-SEG`, `n = 100` Test Split)

| Model | Dice (Mean ± SD) | Dice (Median) | IoU (Mean ± SD) | Sensitivity (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: |
| **U-Net** | `0.7969 ± 0.2327` | `0.8936` | `0.7099 ± 0.2531` | `0.8068 ± 0.2538` |
| **ResUNet++** | `0.7448 ± 0.2664` | `0.8473` | `0.6505 ± 0.2776` | `0.7829 ± 0.2887` |
| **SegFormer-B0** | **`0.8771 ± 0.1625`** | **`0.9326`** | **`0.8079 ± 0.1908`** | **`0.8813 ± 0.1882`** |

### 2. Multi-Centre Cross-Dataset Evaluation (`Protocol A` Dice & `PolypGen2.0`)

| Model | Kvasir-SEG (`n=100`) | CVC-ClinicDB (`n=62`) | CVC-ColonDB (`n=380`) | ETIS-Larib (`n=196`) | PolypGen2.0 Box-IoU / Det. Rate (`n=400`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **U-Net** | `0.8310` | `0.8532` | `0.5497` | `0.3613` | `0.4807` / `75.14%` |
| **ResUNet++** | `0.7695` | `0.8751` | `0.5555` | `0.3311` | `0.4281` / `69.13%` |
| **SegFormer-B0** | `0.8980` | `0.9045` | `0.7148` | `0.6620` | `0.6585` / `89.07%` |
| **SegFormer-B2** | **`0.9211`** | **`0.9344`** | **`0.7948`** | `0.7170` | **`0.7251`** / **`92.35%`** |
| **HSNet** | `0.9120` | `0.9340` | `0.7919` | **`0.7513`** | `0.7166` / `90.71%` |

### 3. Trustworthy AI Evaluation (`src/trustworthy/` & `scripts/run_phase4_trustworthy.py`)
* **Calibration:** Post-hoc temperature scaling (`ECE`, `MCE`, `Brier Score`, `NLL`).
* **Uncertainty:** Predictive Shannon entropy (boundary vs. interior), Test-Time Augmentation (`TTA`) variance, error-detection `AUROC`/`AUPRC`, and selective prediction risk-coverage curves.
* **Explainability:** Integrated Gradients & MoRF/LeRF `AOPC` faithfulness verification.
* **Robustness:** Endoscopic corruption evaluation across blur, noise, contrast, brightness, specular highlights, and compression (`reports/phase4_robustness_results.csv`).

---

## Repository Structure

```
colorectal-scan-ai/
├── configs/
│   └── experiment_config.json                 # Global seed (42), image size (256x256), split & training config
├── data/
│   ├── splits/                                # Paper 1 Kvasir-SEG 800/100/100 splits
│   └── splits_protocol_a/                     # Multi-centre Protocol A splits
├── src/
│   ├── models/                                # UNet, ResUNet++, SegFormer (B0/B2/B4), SegFormerB2Boundary, HSNet
│   ├── data/                                  # KvasirSegDataset & split management
│   ├── evaluation/                            # Dice, IoU, Sensitivity, CombinedLoss, Wilcoxon + Holm, Paper 1 analysis
│   └── trustworthy/                           # Calibration, uncertainty, explainability, robustness
├── scripts/
│   ├── prepare_splits.py                      # Reproducible 80/10/10 split generator
│   ├── train.py                               # Unified training script (Paper 1 & scaled variants)
│   ├── evaluate_baselines.py                  # Baseline evaluation CLI
│   ├── run_paper1_analysis.py                 # Paper 1 Tables 1-5 & Figures 1-3
│   ├── generate_paper1_qualitative_and_tables.py  # Paper 1 Figures 4-5 & Markdown tables
│   ├── run_option2_scaling_and_external.py    # SegFormer-B2 scaling + zero-shot external validation
│   ├── prepare_protocol_a_splits.py           # Protocol A split preparation
│   ├── run_protocol_a_eval.py                 # 4-dataset cross-centre evaluation
│   ├── run_phase2_ablation.py                 # Boundary ablation (SegFormer-B2 vs Edge vs HSNet)
│   ├── run_phase3_polypgen_streaming.py       # PolypGen2.0 multi-centre streaming evaluation
│   └── run_phase4_trustworthy.py              # Calibration, uncertainty, explainability & robustness suite
├── tests/                                     # Automated pytest suite
├── reports/                                   # Verified JSON/CSV results, training histories & figures (fig1-fig9)
├── Colab_Paper1_Runner.ipynb                  # Ready-to-run Google Colab GPU notebook
├── Dockerfile                                 # Reproducible container specification
└── requirements.txt                           # Python dependencies
```

---

## Quickstart

```bash
# 1. Run automated unit tests
python -m pytest tests/ -v

# 2. Prepare Kvasir-SEG 800/100/100 splits (seed=42)
python scripts/prepare_splits.py --image-dir data/Kvasir-SEG/images --mask-dir data/Kvasir-SEG/masks

# 3. Train models (unet | resunetplusplus | segformer | segformer_b2 | segformer_b2_edge | hsnet | all)
python scripts/train.py --model-name segformer --epochs 20 --batch-size 8 --lr 1e-4 --seed 42

# 4. Run Paper 1 evaluation & qualitative figures
python scripts/run_paper1_analysis.py
python scripts/generate_paper1_qualitative_and_tables.py

# 5. Run cross-centre & trustworthy evaluations
python scripts/run_protocol_a_eval.py
python scripts/run_phase4_trustworthy.py
```

*(Note: Trained `.pth` checkpoints and raw downloaded image folders are excluded from Git via `.gitignore` due to GitHub file size limits and can be reproduced directly via `scripts/train.py` or `Colab_Paper1_Runner.ipynb`.)*
