"""Grid-search StarDist post-processing thresholds (prob_thresh, nms_thresh) on Fold 2 (Val),
then evaluate the winning thresholds on full Fold 3 (Test) and save predicted instance maps.

Saves:
  - outputs/segmentation/tuned_thresholds.json
  - outputs/segmentation/threshold_grid.png
  - outputs/segmentation/qualitative_predictions_tuned.png
  - outputs/segmentation/fold3_pred_instances.npy  (2722, 256, 256) uint16 for End-to-End Bloc 2
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from joblib import Parallel, delayed
from tqdm import tqdm

from src.config import CHECKPOINTS_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR
from src.segmentation.metrics import SegmentationMetricsAccumulator, match_instances_iou
from src.segmentation.model import StarDistUNet
from src.segmentation.postprocess import stardist_to_instances


@torch.no_grad()
def predict_fold_raw(
    model: StarDistUNet,
    images: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run GPU inference on selected indices and return (probs_f16, dists_f16)."""
    model.eval()
    n = len(indices)
    h, w = images.shape[1], images.shape[2]
    n_rays = model.dist_head.out_channels

    probs = np.empty((n, h, w), dtype=np.float16)
    dists = np.empty((n, n_rays, h, w), dtype=np.float16)
    use_amp = device.type == "cuda"

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_idx = indices[start:end]
        x_np = np.asarray(images[batch_idx], dtype=np.float32) / 255.0
        x = torch.from_numpy(x_np.transpose(0, 3, 1, 2)).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            p_logits, d_pred = model(x)
            p = torch.sigmoid(p_logits).squeeze(1)
        probs[start:end] = p.half().cpu().numpy()
        dists[start:end] = d_pred.half().cpu().numpy()

    return probs, dists


def _eval_one_patch(
    prob: np.ndarray,
    dist: np.ndarray,
    gt: np.ndarray,
    prob_thresh: float,
    nms_thresh: float,
) -> tuple[int, int, int, float, int, int, int]:
    pred = stardist_to_instances(prob, dist, prob_thresh=prob_thresh, nms_thresh=nms_thresh)
    tp, fp, fn, s_iou = match_instances_iou(gt, pred, iou_thresh=0.5)
    gt_fg = gt > 0
    pred_fg = pred > 0
    fg_inter = int(np.logical_and(gt_fg, pred_fg).sum())
    return tp, fp, fn, s_iou, fg_inter, int(gt_fg.sum()), int(pred_fg.sum())


def _aggregate_stats(results: list[tuple[int, int, int, float, int, int, int]]) -> dict[str, float]:
    acc = SegmentationMetricsAccumulator()
    for tp, fp, fn, s_iou, fg_inter, fg_gt, fg_pred in results:
        acc.tp += tp
        acc.fp += fp
        acc.fn += fn
        acc.sum_iou += s_iou
        acc.fg_inter += fg_inter
        acc.fg_gt += fg_gt
        acc.fg_pred += fg_pred
    return acc.compute()


def save_grid_heatmap(
    prob_grid: list[float],
    nms_grid: list[float],
    pq_matrix: np.ndarray,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(pq_matrix, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(nms_grid)), [f"{v:.2f}" for v in nms_grid])
    ax.set_yticks(range(len(prob_grid)), [f"{v:.2f}" for v in prob_grid])
    ax.set_xlabel("nms_thresh")
    ax.set_ylabel("prob_thresh")
    ax.set_title("Validation bPQ Grid Search (Fold 2)")

    for i in range(len(prob_grid)):
        for j in range(len(nms_grid)):
            ax.text(j, i, f"{pq_matrix[i, j]:.4f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")

    fig.colorbar(im, ax=ax, label="bPQ")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune StarDist NMS thresholds on Val and evaluate Fold 3")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "stardist_best.pt")
    parser.add_argument("--val-fold", type=int, default=2)
    parser.add_argument(
        "--val-split-json",
        type=Path,
        default=None,
        help="Optional val_split_indices.json produced by train.py --val-ratio for leak-free multi-fold val",
    )
    parser.add_argument("--test-fold", type=int, default=3)
    parser.add_argument("--val-samples", type=int, default=600)
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "segmentation")
    return parser.parse_args()


def _load_val_split_arrays(val_split_json: Path, max_samples: int) -> tuple[np.ndarray, np.ndarray]:
    with open(val_split_json, encoding="utf-8") as f:
        info = json.load(f)
    folds = info["train_folds"]
    val_indices = info["val_indices"]
    if len(val_indices) > max_samples:
        pick = np.linspace(0, len(val_indices) - 1, max_samples, dtype=int)
        val_indices = [val_indices[i] for i in pick]

    # Map concatenated global index -> (fold, local_idx)
    imgs_by_fold = [np.load(PROCESSED_DATA_DIR / f"fold{fid}" / "images.npy", mmap_mode="r") for fid in folds]
    insts_by_fold = [np.load(PROCESSED_DATA_DIR / f"fold{fid}" / "instances.npy", mmap_mode="r") for fid in folds]
    offsets = np.cumsum([0] + [len(a) for a in imgs_by_fold])

    n = len(val_indices)
    h, w = imgs_by_fold[0].shape[1], imgs_by_fold[0].shape[2]
    val_imgs = np.empty((n, h, w, 3), dtype=np.uint8)
    val_gts = np.empty((n, h, w), dtype=np.uint16)
    for out_i, g_idx in enumerate(val_indices):
        f_pos = int(np.searchsorted(offsets, g_idx, side="right") - 1)
        loc = g_idx - int(offsets[f_pos])
        val_imgs[out_i] = imgs_by_fold[f_pos][loc]
        val_gts[out_i] = insts_by_fold[f_pos][loc]
    return val_imgs, val_gts


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = StarDistUNet(n_rays=cfg["n_rays"], base_channels=cfg["base_channels"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded {args.checkpoint} (epoch {ckpt['epoch']}) on {device}")

    # 1. Grid search on validation patches
    t0 = time.perf_counter()
    if args.val_split_json is not None and args.val_split_json.exists():
        val_imgs_arr, val_gts = _load_val_split_arrays(args.val_split_json, args.val_samples)
        val_indices = np.arange(len(val_imgs_arr))
        val_probs, val_dists = predict_fold_raw(model, val_imgs_arr, val_indices, device=device)
        del val_imgs_arr
        print(f"Val inference on {len(val_indices)} internal-val patches ({args.val_split_json.name}) done in {time.perf_counter() - t0:.1f}s")
    else:
        val_dir = PROCESSED_DATA_DIR / f"fold{args.val_fold}"
        val_images = np.load(val_dir / "images.npy", mmap_mode="r")
        val_instances = np.load(val_dir / "instances.npy", mmap_mode="r")
        n_val = len(val_images)
        val_indices = np.linspace(0, n_val - 1, min(args.val_samples, n_val), dtype=int)
        val_probs, val_dists = predict_fold_raw(model, val_images, val_indices, device=device)
        val_gts = np.asarray(val_instances[val_indices])
        print(f"Val inference on {len(val_indices)} patches (Fold {args.val_fold}) done in {time.perf_counter() - t0:.1f}s")

    prob_grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
    nms_grid = [0.25, 0.30, 0.35, 0.40, 0.45]

    pq_matrix = np.zeros((len(prob_grid), len(nms_grid)), dtype=np.float64)
    grid_results = []
    best_pq = -1.0
    best_pair = (0.50, 0.35)
    best_val_metrics = None

    with Parallel(n_jobs=args.n_jobs, prefer="threads") as parallel:
        for i, pt in enumerate(prob_grid):
            for j, nt in enumerate(nms_grid):
                res = parallel(
                    delayed(_eval_one_patch)(val_probs[k], val_dists[k], val_gts[k], pt, nt)
                    for k in range(len(val_indices))
                )
                m = _aggregate_stats(res)
                pq_matrix[i, j] = m["pq"]
                grid_results.append({"prob_thresh": pt, "nms_thresh": nt, **m})
                if m["pq"] > best_pq:
                    best_pq = m["pq"]
                    best_pair = (pt, nt)
                    best_val_metrics = m
            print(
                f"  prob_thresh={pt:.2f} -> best bPQ={pq_matrix[i].max():.4f} "
                f"(at nms={nms_grid[int(np.argmax(pq_matrix[i]))]:.2f})"
            )

    best_pt, best_nt = best_pair
    print(
        f"\nBest Val thresholds: prob_thresh={best_pt:.2f}, nms_thresh={best_nt:.2f} | "
        f"Val Dice={best_val_metrics['dice']:.4f} Prec={best_val_metrics['precision']:.4f} "
        f"Rec={best_val_metrics['recall']:.4f} F1@0.5={best_val_metrics['f1_05']:.4f} "
        f"SQ={best_val_metrics['sq']:.4f} bPQ={best_val_metrics['pq']:.4f}"
    )
    save_grid_heatmap(prob_grid, nms_grid, pq_matrix, args.out_dir / "threshold_grid.png")

    # 2. Full Test Fold 3 inference + save predicted instance maps for End-to-End Bloc 2
    del val_probs, val_dists, val_gts
    test_dir = PROCESSED_DATA_DIR / f"fold{args.test_fold}"
    test_images = np.load(test_dir / "images.npy", mmap_mode="r")
    test_instances = np.load(test_dir / "instances.npy", mmap_mode="r")
    n_test = len(test_images)

    print(f"\nRunning full Test Fold {args.test_fold} ({n_test} patches) with prob={best_pt:.2f}, nms={best_nt:.2f}...")
    t0 = time.perf_counter()
    pred_instances = np.empty((n_test, test_images.shape[1], test_images.shape[2]), dtype=np.uint16)
    acc = SegmentationMetricsAccumulator()

    chunk_size = 256
    with Parallel(n_jobs=args.n_jobs, prefer="threads") as parallel:
        for start in tqdm(range(0, n_test, chunk_size), desc="Test Fold"):
            end = min(start + chunk_size, n_test)
            idx = np.arange(start, end)
            p_chunk, d_chunk = predict_fold_raw(model, test_images, idx, device=device)
            preds = parallel(
                delayed(stardist_to_instances)(p_chunk[k], d_chunk[k], prob_thresh=best_pt, nms_thresh=best_nt)
                for k in range(len(idx))
            )
            for k, pred_map in enumerate(preds):
                pred_instances[start + k] = pred_map.astype(np.uint16)
                acc.update(np.asarray(test_instances[start + k]), pred_map)

    test_metrics = acc.compute()
    elapsed = time.perf_counter() - t0
    print(
        f"TUNED TEST RESULTS ({elapsed:.1f}s) -> "
        f"Dice={test_metrics['dice']:.4f} | Precision={test_metrics['precision']:.4f} | "
        f"Recall={test_metrics['recall']:.4f} | F1@0.5={test_metrics['f1_05']:.4f} | "
        f"DQ={test_metrics['dq']:.4f} | SQ={test_metrics['sq']:.4f} | bPQ={test_metrics['pq']:.4f}"
    )

    pred_out_path = args.out_dir / f"fold{args.test_fold}_pred_instances.npy"
    np.save(pred_out_path, pred_instances)
    print(f"Saved predicted test instance maps to {pred_out_path}")

    summary = {
        "best_prob_thresh": best_pt,
        "best_nms_thresh": best_nt,
        "val_metrics_subset": best_val_metrics,
        "test_metrics_full": test_metrics,
        "grid_search": grid_results,
    }
    with open(args.out_dir / "tuned_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
