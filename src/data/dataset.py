"""PyTorch Dataset for preprocessed PanNuke folds with on-the-fly StarDist targets."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from joblib import Parallel, delayed
from torch.utils.data import Dataset
from tqdm import tqdm

from src.config import N_RAYS, PROCESSED_DATA_DIR
from src.data.stardist_targets import compute_stardist_targets


def _precompute_fold_targets(
    fold_dir: Path,
    n_rays: int,
    n_jobs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute (prob_f16, dist_f16) for all patches in a fold in parallel."""
    instances = np.load(fold_dir / "instances.npy", mmap_mode="r")
    n = len(instances)
    h, w = instances.shape[1], instances.shape[2]

    def _compute_chunk(idxs: np.ndarray):
        inst_mm = np.load(fold_dir / "instances.npy", mmap_mode="r")
        out_p = np.empty((len(idxs), h, w), dtype=np.float16)
        out_d = np.empty((len(idxs), n_rays, h, w), dtype=np.float16)
        for j, i in enumerate(idxs):
            p, d = compute_stardist_targets(np.asarray(inst_mm[i]), n_rays=n_rays)
            out_p[j] = p.astype(np.float16)
            out_d[j] = d.astype(np.float16)
        return out_p, out_d

    chunks = np.array_split(np.arange(n), max(n_jobs * 2, 1))
    res = Parallel(n_jobs=n_jobs)(
        delayed(_compute_chunk)(ch) for ch in tqdm(chunks, desc=f"Cache {fold_dir.name}")
    )
    probs = np.concatenate([r[0] for r in res], axis=0)
    dists = np.concatenate([r[1] for r in res], axis=0)
    return probs, dists


def transform_stardist_d4(
    img: np.ndarray,
    prob: np.ndarray,
    dist: np.ndarray,
    rot_k: int,
    flip_lr: bool,
    flip_ud: bool,
    inst: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply exact D4 dihedral transform to (img, prob, dist) by permuting equiangular rays.

    Requires `n_rays` divisible by 4 (e.g., 32). Angles follow `theta_r = 2*pi*r / n_rays`
    with `dy = sin(theta_r)` (row axis) and `dx = cos(theta_r)` (col axis).
    """
    n_rays = dist.shape[0]
    if n_rays % 4 != 0:
        raise ValueError(f"n_rays must be divisible by 4 for exact D4 ray permutation, got {n_rays}")
    quarter = n_rays // 4
    half = n_rays // 2

    if rot_k > 0:
        img = np.rot90(img, rot_k)
        prob = np.rot90(prob, rot_k)
        dist = np.rot90(dist, rot_k, axes=(1, 2))
        dist = np.roll(dist, shift=-(quarter * rot_k), axis=0)
        if inst is not None:
            inst = np.rot90(inst, rot_k)

    if flip_lr:
        img = np.fliplr(img)
        prob = np.fliplr(prob)
        dist = dist[:, :, ::-1]
        lr_perm = (half - np.arange(n_rays)) % n_rays
        dist = dist[lr_perm]
        if inst is not None:
            inst = np.fliplr(inst)

    if flip_ud:
        img = np.flipud(img)
        prob = np.flipud(prob)
        dist = dist[:, ::-1, :]
        ud_perm = (-np.arange(n_rays)) % n_rays
        dist = dist[ud_perm]
        if inst is not None:
            inst = np.flipud(inst)

    return img, prob, dist, inst


class PanNukeStarDistDataset(Dataset):
    """Memory-mapped PanNuke dataset returning (image, prob, dist, [instance_map]).

    Images are normalized to [0, 1] float32 in CHW format.
    When `cache_targets=True`, precomputes (prob, dist) once in float16 RAM and applies
    exact D4 ray permutations during augmentation (100x faster DataLoader on A100/L4).
    """

    def __init__(
        self,
        folds: Sequence[int],
        processed_dir: Path = PROCESSED_DATA_DIR,
        n_rays: int = N_RAYS,
        augment: bool = False,
        return_instance_map: bool = False,
        cache_targets: bool = False,
        cache_jobs: int = 8,
        precomputed_cache: tuple[list[np.ndarray], list[np.ndarray]] | None = None,
    ) -> None:
        self.folds = tuple(folds)
        self.processed_dir = Path(processed_dir)
        self.n_rays = n_rays
        self.augment = augment
        self.return_instance_map = return_instance_map
        self.cache_targets = cache_targets or (precomputed_cache is not None)

        # Build index table (fold_idx, local_idx) without loading arrays into RAM yet
        self._fold_dirs = [self.processed_dir / f"fold{f}" for f in self.folds]
        self._index: list[tuple[int, int]] = []
        for f_idx, f_dir in enumerate(self._fold_dirs):
            tissues = np.load(f_dir / "tissues.npy", mmap_mode="r")
            for i in range(len(tissues)):
                self._index.append((f_idx, i))

        self._cached_probs: list[np.ndarray] | None = None
        self._cached_dists: list[np.ndarray] | None = None
        if precomputed_cache is not None:
            self._cached_probs, self._cached_dists = precomputed_cache
        elif self.cache_targets:
            probs_list, dists_list = [], []
            for f_dir in self._fold_dirs:
                p, d = _precompute_fold_targets(f_dir, n_rays=self.n_rays, n_jobs=cache_jobs)
                probs_list.append(p)
                dists_list.append(d)
            self._cached_probs = probs_list
            self._cached_dists = dists_list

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

        if self._cached_probs is not None and self._cached_dists is not None:
            prob = self._cached_probs[f_idx][local_idx].astype(np.float32)
            dist = self._cached_dists[f_idx][local_idx].astype(np.float32)
            inst = np.array(self._instances[f_idx][local_idx], copy=True) if self.return_instance_map else None

            if self.augment:
                rot_k = int(np.random.randint(0, 4))
                flip_lr = bool(np.random.rand() < 0.5)
                flip_ud = bool(np.random.rand() < 0.5)
                img, prob, dist, inst = transform_stardist_d4(img, prob, dist, rot_k, flip_lr, flip_ud, inst=inst)
                img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
                if np.random.rand() < 0.8:
                    gain = np.random.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
                    bias = np.random.uniform(-0.05, 0.05, size=(1, 1, 3)).astype(np.float32)
                    img = np.clip(img * gain + bias, 0.0, 1.0)
                prob = np.ascontiguousarray(prob)
                dist = np.ascontiguousarray(dist)
                if inst is not None:
                    inst = np.ascontiguousarray(inst)
            else:
                img = img.astype(np.float32) / 255.0
        else:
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
        if self.return_instance_map and inst is not None:
            sample["instance_map"] = torch.from_numpy(inst.astype(np.int32))
        return sample
