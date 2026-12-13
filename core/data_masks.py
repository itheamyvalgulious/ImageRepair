"""Unified data pipeline, deterministic splits, and 5 stress mask generators.

STRICT MASK CONVENTION:
    M == 1.0 : Known / visible pixels (observed)
    M == 0.0 : Missing / corrupted pixels (to be inpainted)
Image tensor range: float32 in [-1.0, 1.0], shape [B, 3, 256, 256].
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset


def pil_to_tensor_neg1_1(img: Image.Image, image_size: int = 256) -> torch.Tensor:
    """Convert PIL RGB image to float32 tensor in [-1, 1] with shape [3, H, W]."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def tensor_neg1_1_to_pil(x: torch.Tensor) -> Image.Image:
    """Convert [3, H, W] tensor in [-1, 1] to PIL RGB image."""
    x = x.detach().cpu().clamp(-1.0, 1.0)
    arr = ((x.permute(1, 2, 0).numpy() + 1.0) * 127.5).round().astype(np.uint8)
    return Image.fromarray(arr)


def generate_mask(
    mask_type: str,
    image_size: int = 256,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Generate a single-channel binary mask tensor [1, H, W] where 1=known, 0=missing."""
    if rng is None:
        rng = np.random.default_rng(seed)

    H = W = image_size
    mask = np.ones((H, W), dtype=np.float32)

    if mask_type in ("center_box", "noisy_observation"):
        box = H // 2
        top = (H - box) // 2
        left = (W - box) // 2
        mask[top : top + box, left : left + box] = 0.0

    elif mask_type == "half_face":
        # Randomly choose left-half or bottom-half occlusion (50% area)
        mode = int(rng.integers(0, 2))
        if mode == 0:
            mask[:, : W // 2] = 0.0
        else:
            mask[H // 2 :, :] = 0.0

    elif mask_type == "semantic_eyes_mouth":
        # CelebA-HQ aligned landmarks: eyes ~[38%-54% H], mouth ~[68%-84% H]
        mode = int(rng.integers(0, 2))
        if mode == 0:
            mask[int(0.36 * H) : int(0.55 * H), int(0.18 * W) : int(0.82 * W)] = 0.0
        else:
            mask[int(0.64 * H) : int(0.86 * H), int(0.24 * W) : int(0.76 * W)] = 0.0

    elif mask_type == "free_form":
        # Random thick brush strokes covering ~30%-60% of the image
        pil_m = Image.new("L", (W, H), 255)
        draw = ImageDraw.Draw(pil_m)
        num_strokes = int(rng.integers(4, 9))
        for _ in range(num_strokes):
            num_verts = int(rng.integers(3, 6))
            width = int(rng.integers(max(3, H // 20), max(8, H // 8)))
            pts = [
                (int(rng.integers(0, W)), int(rng.integers(0, H)))
                for _ in range(num_verts)
            ]
            draw.line(pts, fill=0, width=width, joint="curve")
            for px, py in pts:
                r = width // 2
                draw.ellipse((px - r, py - r, px + r, py + r), fill=0)
        mask = (np.asarray(pil_m, dtype=np.float32) > 127.5).astype(np.float32)

    else:
        raise ValueError(f"Unknown mask_type: {mask_type}")

    return torch.from_numpy(mask).unsqueeze(0)


def generate_random_training_mask(
    image_size: int = 256,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    """Sample diverse masks during Stage 2/3 training (mix of box, half, semantic, free-form)."""
    if rng is None:
        rng = np.random.default_rng()
    choices = ("center_box", "half_face", "free_form", "semantic_eyes_mouth")
    probs = (0.20, 0.20, 0.45, 0.15)
    mtype = str(rng.choice(choices, p=probs))
    return generate_mask(mtype, image_size=image_size, rng=rng)


def corrupt_observation(
    x_gt: torch.Tensor,
    mask: torch.Tensor,
    obs_sigma: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Construct observed corrupted image y = M * (x_gt + sigma_y * eps)."""
    if obs_sigma > 0.0:
        noise = torch.randn(x_gt.shape, generator=generator, device=x_gt.device, dtype=x_gt.dtype)
        y = mask * (x_gt + obs_sigma * noise).clamp(-1.0, 1.0)
    else:
        y = mask * x_gt
    return y


def get_deterministic_splits(
    total_size: int = 30000,
    train_size: int = 28000,
    val_size: int = 1000,
    test_size: int = 1000,
    seed: int = 2026,
) -> Dict[str, List[int]]:
    """Return strictly disjoint train/val/test indices so test data is never leaked."""
    assert train_size + val_size + test_size <= total_size
    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_size).tolist()
    return {
        "train": perm[:train_size],
        "val": perm[train_size : train_size + val_size],
        "test": perm[train_size + val_size : train_size + val_size + test_size],
    }


class CelebAHQInpaintDataset(Dataset):
    """HuggingFace CelebA-HQ 256x256 wrapper with strict split isolation."""

    def __init__(
        self,
        hf_dataset_obj,
        indices: List[int],
        image_size: int = 256,
        mask_type: Optional[str] = None,
        obs_sigma: float = 0.0,
        deterministic_mask: bool = False,
        base_seed: int = 2026,
    ):
        self.ds = hf_dataset_obj
        self.indices = indices
        self.image_size = image_size
        self.mask_type = mask_type
        self.obs_sigma = obs_sigma
        self.deterministic_mask = deterministic_mask
        self.base_seed = base_seed

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        real_idx = self.indices[idx]
        item = self.ds[real_idx]
        img = item["image"] if isinstance(item, dict) else item
        x_gt = pil_to_tensor_neg1_1(img, self.image_size)

        if self.deterministic_mask:
            rng = np.random.default_rng(self.base_seed + real_idx)
            gen = torch.Generator().manual_seed(self.base_seed + real_idx)
        else:
            rng = np.random.default_rng()
            gen = None

        if self.mask_type is None:
            mask = generate_random_training_mask(self.image_size, rng=rng)
        else:
            mask = generate_mask(self.mask_type, image_size=self.image_size, rng=rng)

        y = corrupt_observation(x_gt, mask, obs_sigma=self.obs_sigma, generator=gen)
        return {"x_gt": x_gt, "mask": mask, "y": y, "index": torch.tensor(real_idx, dtype=torch.long)}


class FolderImageDataset(Dataset):
    """Generic image folder dataset for OOD wild portraits (unaligned, side-profile, etc.)."""

    def __init__(
        self,
        folder: str | Path,
        image_size: int = 256,
        mask_type: str = "center_box",
        obs_sigma: float = 0.0,
        base_seed: int = 9999,
    ):
        self.folder = Path(folder)
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        self.paths = sorted(p for p in self.folder.iterdir() if p.suffix.lower() in exts)
        self.image_size = image_size
        self.mask_type = mask_type
        self.obs_sigma = obs_sigma
        self.base_seed = base_seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img = Image.open(self.paths[idx]).convert("RGB")
        x_gt = pil_to_tensor_neg1_1(img, self.image_size)
        rng = np.random.default_rng(self.base_seed + idx)
        gen = torch.Generator().manual_seed(self.base_seed + idx)
        mask = generate_mask(self.mask_type, image_size=self.image_size, rng=rng)
        y = corrupt_observation(x_gt, mask, obs_sigma=self.obs_sigma, generator=gen)
        return {"x_gt": x_gt, "mask": mask, "y": y, "index": torch.tensor(idx, dtype=torch.long)}
