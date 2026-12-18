"""Parallel Pathomics feature extraction for GT PanNuke folds and StarDist-predicted masks.

Saves compact `.npz` feature tables under `outputs/pathomics/`:
  - fold1_gt_features.npz  (X, y_multiclass, y_binary, patch_ids, instance_ids, tissues, feature_names)
  - fold2_gt_features.npz
  - fold3_gt_features.npz
  - fold3_pred_features.npz  (extracted from StarDist predictions, with matched GT labels for E2E eval)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from src.config import NEOPLASTIC_CLASS_ID, OUTPUTS_DIR, PROCESSED_DATA_DIR
from src.pathomics.features import FEATURE_NAMES, extract_patch_features


def _extract_chunk(
    fold_dir: Path,
    pred_instances_path: Path | None,
    indices: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    images = np.load(fold_dir / "images.npy", mmap_mode="r")
    tissues = np.load(fold_dir / "tissues.npy", mmap_mode="r")
    classes = np.load(fold_dir / "classes.npy", mmap_mode="r")
    instances = (
        np.load(pred_instances_path, mmap_mode="r")
        if pred_instances_path is not None
        else np.load(fold_dir / "instances.npy", mmap_mode="r")
    )
    feats_list, patch_list, inst_list, tissue_list, label_list = [], [], [], [], []
    for idx in indices:
        img = np.asarray(images[idx])
        inst_map = np.asarray(instances[idx])
        cls_map = np.asarray(classes[idx])
        feats, inst_ids, lbls = extract_patch_features(img, inst_map, class_map=cls_map)
        if feats.shape[0] == 0:
            continue
        feats_list.append(feats)
        patch_list.append(np.full(feats.shape[0], int(idx), dtype=np.int32))
        inst_list.append(inst_ids)
        tissue_list.append(np.full(feats.shape[0], int(tissues[idx]), dtype=np.uint8))
        if lbls is not None:
            label_list.append(lbls)
    return feats_list, patch_list, inst_list, tissue_list, label_list


def extract_fold(
    fold_id: int,
    out_path: Path,
    pred_instances_path: Path | None = None,
    n_jobs: int = 16,
) -> dict:
    fold_dir = PROCESSED_DATA_DIR / f"fold{fold_id}"
    tissues = np.load(fold_dir / "tissues.npy", mmap_mode="r")
    mode_str = f"Fold {fold_id} (StarDist predicted)" if pred_instances_path is not None else f"Fold {fold_id} (GT)"

    n_patches = len(tissues)
    chunks = np.array_split(np.arange(n_patches), max(n_jobs * 4, 1))
    t0 = time.perf_counter()

    results = Parallel(n_jobs=n_jobs)(
        delayed(_extract_chunk)(fold_dir, pred_instances_path, chunk)
        for chunk in tqdm(chunks, desc=mode_str)
    )

    all_feats, all_patches, all_insts, all_tissues, all_labels = [], [], [], [], []
    for fl, pl, il, tl, ll in results:
        all_feats.extend(fl)
        all_patches.extend(pl)
        all_insts.extend(il)
        all_tissues.extend(tl)
        all_labels.extend(ll)

    X = np.concatenate(all_feats, axis=0)
    patch_ids = np.concatenate(all_patches, axis=0)
    instance_ids = np.concatenate(all_insts, axis=0)
    tissue_ids = np.concatenate(all_tissues, axis=0)
    y_multiclass = np.concatenate(all_labels, axis=0)  # 0 (no GT overlap) or 1..5

    # For GT masks, filter out any degenerate 0-label artifact (should be ~0)
    if pred_instances_path is None:
        valid = y_multiclass > 0
        X = X[valid]
        patch_ids = patch_ids[valid]
        instance_ids = instance_ids[valid]
        tissue_ids = tissue_ids[valid]
        y_multiclass = y_multiclass[valid]

    y_binary = (y_multiclass == NEOPLASTIC_CLASS_ID).astype(np.int32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X,
        y_multiclass=y_multiclass,
        y_binary=y_binary,
        patch_ids=patch_ids,
        instance_ids=instance_ids,
        tissues=tissue_ids,
        feature_names=np.array(FEATURE_NAMES),
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[{mode_str}] Extracted {X.shape[0]} nuclei x {X.shape[1]} features in {elapsed:.1f}s "
        f"(Neoplastic={int(y_binary.sum())} / {len(y_binary)}, {100.0 * y_binary.mean():.1f}%) -> {out_path}"
    )
    return {"mode": mode_str, "n_nuclei": int(X.shape[0]), "n_features": int(X.shape[1]), "time_s": round(elapsed, 2)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Pathomics features for PanNuke folds")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--pred-instances",
        type=Path,
        default=OUTPUTS_DIR / "segmentation" / "fold3_pred_instances.npy",
        help="Optional StarDist-predicted instance maps for Fold 3 end-to-end extraction",
    )
    parser.add_argument("--pred-fold", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "pathomics")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for fold_id in args.folds:
        extract_fold(fold_id, args.out_dir / f"fold{fold_id}_gt_features.npz", pred_instances_path=None, n_jobs=args.n_jobs)

    if args.pred_instances is not None and args.pred_instances.exists():
        extract_fold(
            args.pred_fold,
            args.out_dir / f"fold{args.pred_fold}_pred_features.npz",
            pred_instances_path=args.pred_instances,
            n_jobs=args.n_jobs,
        )
    else:
        print(f"Note: {args.pred_instances} not found yet; skipped predicted-mask extraction.")


if __name__ == "__main__":
    main()
