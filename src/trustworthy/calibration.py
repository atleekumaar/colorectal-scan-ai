"""
Phase 4 Probability Calibration & Validation-Fitted Temperature Scaling.
"""

from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def compute_calibration_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    num_bins: int = 15
) -> Dict[str, float]:
    p = probs.reshape(-1).astype(np.float64)
    y = targets.reshape(-1).astype(np.float64)

    brier = float(np.mean((p - y) ** 2))
    eps = 1e-7
    p_clip = np.clip(p, eps, 1.0 - eps)
    nll = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    mce = 0.0
    total = len(p)

    for i in range(num_bins):
        low, high = bins[i], bins[i + 1]
        in_bin = (p >= low) & (p < high) if i < num_bins - 1 else (p >= low) & (p <= high)
        cnt = np.sum(in_bin)
        if cnt > 0:
            acc = float(np.mean(y[in_bin]))
            conf = float(np.mean(p[in_bin]))
            gap = abs(acc - conf)
            ece += (cnt / total) * gap
            if gap > mce:
                mce = gap

    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier_score": brier,
        "nll": nll
    }


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling fitted on validation logits."""
    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * init_temp)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.05)

    def fit(self, val_logits: torch.Tensor, val_targets: torch.Tensor) -> float:
        device = val_logits.device
        self.to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.LBFGS([self.temperature], lr=0.05, max_iter=50)

        def closure():
            optimizer.zero_grad()
            loss = criterion(self.forward(val_logits), val_targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            self.temperature.clamp_(min=0.05, max=10.0)
        return float(self.temperature.item())
