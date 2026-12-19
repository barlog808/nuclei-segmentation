"""Unsupervised K-Means RGB pixel clustering baseline for 2D nuclei segmentation.

For each 256x256 H&E patch:
  1. Flatten pixels to (65536, 3) RGB in [0, 1] and cluster with MiniBatchKMeans (K=2).
  2. Select the darker cluster (lower mean RGB intensity = purple hematoxylin nuclei) as foreground.
  3. Apply connected-components labeling (`scipy.ndimage.label`) and remove tiny noise (< 6 px)
     to produce an `instance_map`.
Evaluated on PanNuke Test Fold 3 with the exact same metrics as StarDist (Dice, F1@0.5, DQ, SQ, bPQ).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.ndimage import label as cc_label
from sklearn.cluster import MiniBatchKMeans

from src.config import OUTPUTS_DIR, PROCESSED_DATA_DIR, SEED
from src.segmentation.metrics import SegmentationMetricsAccumulator, match_instances_iou


def segment_kmeans_patch(img_rgb: np.ndarray, min_area: int = 6) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    pixels = (img_rgb.reshape(-1, 3).astype(np.float32)) / 255.0
    km = MiniBatchKMeans(n_clusters=2, random_state=SEED, n_init=3, batch_size=2048)
    labels = km.fit_predict(pixels)
    dark_cluster = int(np.argmin(km.cluster_centers_.mean(axis=1)))
    fg = (labels == dark_cluster).reshape(h, w)

    inst_map, n_comp = cc_label(fg)
    if n_comp > 0 and min_area > 1:
        counts = np.bincount(inst_map.ravel())
        small = counts < min_area
        small[0] = False
        inst_map[small[inst_map]] = 0
    return inst_map.astype(np.int32)


def _eval_chunk(fold_dir: Path, indices: np.ndarray) -> tuple[int, int, int, float, int, int, int, float]:
    images = np.load(fold_dir / "images.npy", mmap_mode="r")
    gt_instances = np.load(fold_dir / "instances.npy", mmap_mode="r")
    tp_s = fp_s = fn_s = fg_i_s = fg_g_s = fg_p_s = 0
    iou_s = 0.0
    t0 = time.perf_counter()
    for idx in indices:
        img = np.asarray(images[idx])
        gt = np.asarray(gt_instances[idx])
        pred = segment_kmeans_patch(img)
        tp, fp, fn, s_iou = match_instances_iou(gt, pred, iou_thresh=0.5)
        tp_s += tp
        fp_s += fp
        fn_s += fn
        iou_s += s_iou
        gt_fg = gt > 0
        pred_fg = pred > 0
        fg_i_s += int(np.logical_and(gt_fg, pred_fg).sum())
        fg_g_s += int(gt_fg.sum())
        fg_p_s += int(pred_fg.sum())
    elapsed = time.perf_counter() - t0
    return tp_s, fp_s, fn_s, iou_s, fg_i_s, fg_g_s, fg_p_s, elapsed


def main() -> None:
    fold_dir = PROCESSED_DATA_DIR / "fold3"
    n_test = len(np.load(fold_dir / "tissues.npy", mmap_mode="r"))
    chunks = np.array_split(np.arange(n_test), 28)

    t0 = time.perf_counter()
    res = Parallel(n_jobs=14)(delayed(_eval_chunk)(fold_dir, ch) for ch in chunks)
    wall_s = time.perf_counter() - t0

    acc = SegmentationMetricsAccumulator()
    cpu_total_s = 0.0
    for tp, fp, fn, s_iou, fg_i, fg_g, fg_p, el in res:
        acc.tp += tp
        acc.fp += fp
        acc.fn += fn
        acc.sum_iou += s_iou
        acc.fg_inter += fg_i
        acc.fg_gt += fg_g
        acc.fg_pred += fg_p
        cpu_total_s += el

    m = acc.compute()
    m["avg_ms_per_patch_single_core"] = round(1000.0 * cpu_total_s / n_test, 2)
    m["wall_time_s"] = round(wall_s, 2)
    m["n_patches"] = n_test

    out_path = OUTPUTS_DIR / "segmentation" / "kmeans_baseline_fold3.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)

    print(
        f"K-MEANS BASELINE (Fold 3, n={n_test}, {wall_s:.1f}s) -> "
        f"Dice={m['dice']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | "
        f"F1@0.5={m['f1_05']:.4f} | SQ={m['sq']:.4f} | bPQ={m['pq']:.4f} | "
        f"{m['avg_ms_per_patch_single_core']:.1f} ms/patch"
    )


if __name__ == "__main__":
    main()
