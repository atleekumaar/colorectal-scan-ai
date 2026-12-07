"""
Dataset loaders and transforms for Kvasir-SEG polyp segmentation.
"""

from typing import Optional, Callable, List, Tuple
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class KvasirSegDataset(Dataset):
    """
    Kvasir-SEG Dataset for polyp semantic segmentation.
    Loads RGB image and corresponding binary ground truth mask.
    Resizes both to (target_size, target_size), e.g. (256, 256).
    """
    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        image_size: Tuple[int, int] = (256, 256),
        transform: Optional[Callable] = None
    ):
        assert len(image_paths) == len(mask_paths), (
            f"Image count ({len(image_paths)}) does not match mask count ({len(mask_paths)})"
        )
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.image_size = image_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        # Load image (RGB)
        image = Image.open(img_path).convert("RGB")
        image = image.resize(self.image_size, Image.BILINEAR)
        img_arr = np.array(image, dtype=np.float32) / 255.0  # (H, W, 3) in [0, 1]

        # Load mask (Grayscale)
        mask = Image.open(mask_path).convert("L")
        mask = mask.resize(self.image_size, Image.NEAREST)
        mask_arr = np.array(mask, dtype=np.float32) / 255.0
        mask_arr = (mask_arr > 0.5).astype(np.float32)  # Binary {0.0, 1.0}

        # Convert to Torch Tensors: Image -> (3, H, W), Mask -> (1, H, W)
        img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_arr).unsqueeze(0)

        if self.transform is not None:
            img_tensor, mask_tensor = self.transform(img_tensor, mask_tensor)

        return img_tensor, mask_tensor, os.path.basename(img_path)

