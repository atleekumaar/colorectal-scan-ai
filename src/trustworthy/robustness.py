"""
Phase 4 Controlled Endoscopic Optical Corruptions (Severities 1-5):
Gaussian Blur, Contrast Attenuation, Brightness Shift, Gaussian Noise,
Specular Highlights, and JPEG Compression.
"""

import io
import numpy as np
import torch
import cv2
from PIL import Image


def apply_endoscopic_corruption(img: torch.Tensor, name: str, severity: int = 1) -> torch.Tensor:
    """
    Applies corruption to a single (3, H, W) tensor in [0, 1].
    """
    sev = max(1, min(5, severity)) - 1

    if name == "gaussian_blur":
        kernels = [3, 5, 7, 9, 11]
        sigmas = [0.5, 1.0, 1.5, 2.0, 3.0]
        arr = np.ascontiguousarray((img.detach().cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8))
        out = cv2.GaussianBlur(arr, (kernels[sev], kernels[sev]), sigmaX=sigmas[sev])
        return torch.from_numpy(out.astype(np.float32) / 255.0).permute(2, 0, 1).to(img.device)

    elif name == "contrast_attenuation":
        factors = [0.85, 0.70, 0.55, 0.40, 0.25]
        mean_v = img.mean()
        return torch.clamp((img - mean_v) * factors[sev] + mean_v, 0.0, 1.0)

    elif name == "brightness_shift":
        shifts = [0.08, 0.16, 0.24, 0.32, 0.40]
        return torch.clamp(img + shifts[sev], 0.0, 1.0)

    elif name == "gaussian_noise":
        stds = [0.02, 0.05, 0.08, 0.12, 0.18]
        gen = torch.Generator(device=img.device).manual_seed(42 + severity)
        noise = torch.randn(img.shape, generator=gen, device=img.device, dtype=img.dtype) * stds[sev]
        return torch.clamp(img + noise, 0.0, 1.0)

    elif name == "specular_highlights":
        n_spots = [3, 6, 10, 15, 22][sev]
        radius = [4, 6, 8, 10, 14][sev]
        arr = np.ascontiguousarray((img.detach().cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8))
        h, w = arr.shape[:2]
        rng = np.random.default_rng(42 + severity)
        for _ in range(n_spots):
            cx = int(rng.integers(radius, max(radius + 1, w - radius)))
            cy = int(rng.integers(radius, max(radius + 1, h - radius)))
            cv2.circle(arr, (cx, cy), radius, (255, 255, 255), -1)
        return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).to(img.device)

    elif name == "jpeg_compression":
        qualities = [80, 60, 40, 20, 10]
        arr = np.ascontiguousarray((img.detach().cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8))
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=qualities[sev])
        buf.seek(0)
        dec = Image.open(buf).convert("RGB")
        return torch.from_numpy(np.array(dec, dtype=np.float32) / 255.0).permute(2, 0, 1).to(img.device)

    else:
        raise ValueError(f"Unknown corruption: {name}")
