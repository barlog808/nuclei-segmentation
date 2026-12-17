"""PyTorch Dataset for preprocessed PanNuke folds with on-the-fly StarDist targets."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import N_RAYS, PROCESSED_DATA_DIR
from src.data.stardist_targets import compute_stardist_targets


class PanNukeStarDistDataset(Dataset):
    """Memory-mapped PanNuke dataset returning (image, prob, dist, instance_map).

    Images are normalized to [0, 1] float32 in CHW format.
    During training, applies exact 90-degree dihedral augmentations (rotations + flips)
    and mild H&E brightness/contrast/color jitter before computing StarDist targets.
    """

    def __init__(
        self,
        folds: Sequence[int],
        processed_dir: Path = PROCESSED_DATA_DIR,
        n_rays: int = N_RAYS,
        augment: bool = False,
        return_instance_map: bool = False,
    ) -> None:
        self.folds = tuple(folds)
        self.processed_dir = Path(processed_dir)
        self.n_rays = n_rays
        self.augment = augment
        self.return_instance_map = return_instance_map

        # Build index table (fold_idx, local_idx) without loading arrays into RAM yet
        self._fold_dirs = [self.processed_dir / f"fold{f}" for f in self.folds]
        self._index: list[tuple[int, int]] = []
        for f_idx, f_dir in enumerate(self._fold_dirs):
            tissues = np.load(f_dir / "tissues.npy", mmap_mode="r")
            for i in range(len(tissues)):
                self._index.append((f_idx, i))

        # Lazily opened per worker process for multiprocessing safety
        self._images = None
        self._instances = None

    def _ensure_open(self) -> None:
        if self._images is None:
            self._images = [
                np.load(f_dir / "images.npy", mmap_mode="r") for f_dir in self._fold_dirs
            ]
            self._instances = [
                np.load(f_dir / "instances.npy", mmap_mode="r") for f_dir in self._fold_dirs
            ]

    def __len__(self) -> int:
        return len(self._index)

    @staticmethod
    def _apply_augmentations(
        img: np.ndarray,
        inst: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Random 90-degree rotations, flips, and mild H&E color/intensity jitter."""
        # Dihedral group D4: 4 rotations x 2 horizontal flips (exact on discrete masks)
        k = int(np.random.randint(0, 4))
        if k > 0:
            img = np.rot90(img, k)
            inst = np.rot90(inst, k)
        if np.random.rand() < 0.5:
            img = np.fliplr(img)
            inst = np.fliplr(inst)
        if np.random.rand() < 0.5:
            img = np.flipud(img)
            inst = np.flipud(inst)

        img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
        inst = np.ascontiguousarray(inst)

        # Mild brightness / contrast / channel scaling (preserves H&E stain realism)
        if np.random.rand() < 0.8:
            gain = np.random.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
            bias = np.random.uniform(-0.05, 0.05, size=(1, 1, 3)).astype(np.float32)
            img = np.clip(img * gain + bias, 0.0, 1.0)

        return img, inst

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self._ensure_open()
        f_idx, local_idx = self._index[idx]

        img = np.array(self._images[f_idx][local_idx], copy=True)
        inst = np.array(self._instances[f_idx][local_idx], copy=True)

        if self.augment:
            img, inst = self._apply_augmentations(img, inst)
        else:
            img = img.astype(np.float32) / 255.0

        prob, dist = compute_stardist_targets(inst, n_rays=self.n_rays)

        sample = {
            "image": torch.from_numpy(img.transpose(2, 0, 1)),  # (3, H, W)
            "prob": torch.from_numpy(prob[None, ...]),          # (1, H, W)
            "dist": torch.from_numpy(dist),                     # (R, H, W)
        }
        if self.return_instance_map:
            sample["instance_map"] = torch.from_numpy(inst.astype(np.int32))
        return sample
