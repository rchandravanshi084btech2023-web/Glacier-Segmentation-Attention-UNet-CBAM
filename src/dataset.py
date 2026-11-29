"""PyTorch Dataset and DataLoader builders for 8-channel glacier segmentation."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def sync_split_to_local_ssd(src_dir: str | Path, dst_dir: str | Path) -> Path:
    """Copy processed .npz patches from Google Drive to fast local Colab SSD cache."""
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_files = sorted(src_dir.glob("*.npz"))
    existing = {p.name for p in dst_dir.glob("*.npz")}
    for fp in src_files:
        if fp.name not in existing:
            shutil.copy2(fp, dst_dir / fp.name)
    return dst_dir


class GlacierPatchDataset(Dataset):
    """Loads [8, 256, 256] normalized multispectral patches and [1, 256, 256] masks."""

    def __init__(
        self,
        patch_dir: str | Path,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.patch_dir = Path(patch_dir)
        self.files: List[Path] = sorted(self.patch_dir.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz patch files found in {self.patch_dir}")
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        fp = self.files[idx]
        with np.load(fp) as data:
            image = data["image"].astype(np.float32)       # [8, H, W]
            mask = data["mask"].astype(np.float32)         # [1, H, W]
            valid = data["valid_mask"].astype(np.float32)  # [1, H, W]

        if self.augment:
            # Lightweight dihedral group augmentations preserving spectral/spatial alignment
            if self.rng.random() < 0.5:
                image = np.flip(image, axis=2).copy()
                mask = np.flip(mask, axis=2).copy()
                valid = np.flip(valid, axis=2).copy()
            if self.rng.random() < 0.5:
                image = np.flip(image, axis=1).copy()
                mask = np.flip(mask, axis=1).copy()
                valid = np.flip(valid, axis=1).copy()
            k = int(self.rng.integers(0, 4))
            if k > 0:
                image = np.rot90(image, k=k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k=k, axes=(1, 2)).copy()
                valid = np.rot90(valid, k=k, axes=(1, 2)).copy()

        return (
            torch.from_numpy(image),
            torch.from_numpy(mask),
            torch.from_numpy(valid),
            fp.stem,
        )


def build_dataloader(
    patch_dir: str | Path,
    batch_size: int = 16,
    shuffle: bool = False,
    augment: bool = False,
    num_workers: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
) -> DataLoader:
    """Create a PyTorch DataLoader optimized for GPU training."""
    ds = GlacierPatchDataset(patch_dir=patch_dir, augment=augment, seed=seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
