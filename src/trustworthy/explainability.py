"""
Phase 4 Explainability & Faithfulness:
- Integrated Gradients for segmentation masks
- MoRF / LeRF Area Over Perturbation Curve (AOPC) faithfulness evaluation
"""

from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn


def integrated_gradients(
    model: nn.Module,
    image: torch.Tensor,
    target_mask: Optional[torch.Tensor] = None,
    steps: int = 16
) -> torch.Tensor:
    """
    Computes path-integrated gradients w.r.t. zero baseline.
    image: (1, 3, H, W)
    Returns normalized attribution map (1, 1, H, W) in [0, 1].
    """
    model.eval()
    device = image.device
    baseline = torch.zeros_like(image, device=device)

    with torch.no_grad():
        if target_mask is None:
            probs = torch.sigmoid(model(image))
            target_mask = (probs >= 0.5).float()
            if target_mask.sum() == 0:
                thresh = torch.quantile(probs.view(-1), 0.95)
                target_mask = (probs >= thresh).float()

    alphas = torch.linspace(0.0, 1.0, steps + 1, device=device)
    acc_grads = torch.zeros_like(image)

    for alpha in alphas[1:]:
        interp = (baseline + alpha * (image - baseline)).detach().requires_grad_(True)
        logits = model(interp)
        score = (logits * target_mask).sum()
        model.zero_grad()
        score.backward()
        if interp.grad is not None:
            acc_grads += interp.grad.detach()

    attr = ((image - baseline) * (acc_grads / steps)).abs().sum(dim=1, keepdim=True)
    s_min, s_max = attr.min(), attr.max()
    if (s_max - s_min) > 1e-8:
        attr = (attr - s_min) / (s_max - s_min)
    return attr


@torch.no_grad()
def evaluate_morf_lerf_aopc(
    model: nn.Module,
    image: torch.Tensor,
    attr_map: torch.Tensor,
    target_mask: torch.Tensor,
    steps: int = 5,
    step_fraction: float = 0.05
) -> Dict[str, float]:
    """
    Compares Most-Relevant-First (MoRF) vs Least-Relevant-First (LeRF)
    perturbation score drops (AOPC). Higher MoRF AOPC - LeRF AOPC = more faithful.
    """
    model.eval()
    denom = max(1.0, float(target_mask.sum().item()))
    orig_score = float((torch.sigmoid(model(image)) * target_mask).sum().item()) / denom

    h, w = attr_map.shape[-2:]
    k_step = max(1, int(h * w * step_fraction))
    flat = attr_map.view(-1)
    morf_idx = torch.argsort(flat, descending=True)
    lerf_idx = torch.argsort(flat, descending=False)

    morf_drops, lerf_drops = [], []
    base_flat = image.view(1, 3, -1)

    for s in range(1, steps + 1):
        p_morf = base_flat.clone()
        p_morf[:, :, morf_idx[:s * k_step]] = 0.0
        sc_m = float((torch.sigmoid(model(p_morf.view(1, 3, h, w))) * target_mask).sum().item()) / denom
        morf_drops.append(orig_score - sc_m)

        p_lerf = base_flat.clone()
        p_lerf[:, :, lerf_idx[:s * k_step]] = 0.0
        sc_l = float((torch.sigmoid(model(p_lerf.view(1, 3, h, w))) * target_mask).sum().item()) / denom
        lerf_drops.append(orig_score - sc_l)

    return {
        "morf_aopc": float(np.mean(morf_drops)),
        "lerf_aopc": float(np.mean(lerf_drops)),
        "faithfulness_gap": float(np.mean(morf_drops) - np.mean(lerf_drops))
    }
