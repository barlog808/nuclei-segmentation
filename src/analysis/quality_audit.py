"""Dataset Quality Control (QC) & Inter-Organ Variability Audit for PanNuke.

Directly addresses key medical-AI data quality questions:
  1. Blur / Out-of-focus patches: Laplacian variance per patch across all 7,901 patches,
     correlated with StarDist segmentation bPQ & Dice on Test Fold 3.
  2. Blood / Erythrocyte regions: bright-red/eosin-dominant, hematoxylin-free pixel detection
     across patches, measuring StarDist false-positive nucleus rate inside blood regions.
  3. Inter-organ variability: per-organ RGB/H&E color statistics, nuclear density, and
     between-organ vs. within-organ variance across all 19 PanNuke organs.

Outputs:
  - outputs/analysis/quality_audit.json
  - outputs/analysis/qc_blur_blood_variability.png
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
from joblib import Parallel, delayed
from scipy.ndimage import laplace

from src.config import OUTPUTS_DIR, PROCESSED_DATA_DIR, TISSUE_NAMES
from src.segmentation.metrics import SegmentationMetricsAccumulator, match_instances_iou


def detect_blood_mask(img_f: np.ndarray) -> np.ndarray:
    """Heuristic H&E erythrocyte (red blood cell) mask: bright red/eosin without purple hematoxylin.

    Erythrocytes in H&E exhibit high Red intensity, strong R-G and R-B dominance, and are not
    white background (G < 0.72, B < 0.72).
    """
    r, g, b = img_f[:, :, 0], img_f[:, :, 1], img_f[:, :, 2]
    return (r > 0.55) & ((r - g) > 0.22) & ((r - b) > 0.14) & (g < 0.72) & (b < 0.72)


def _audit_fold_chunk(fold_dir: Path, indices: np.ndarray) -> dict[str, np.ndarray]:
    images = np.load(fold_dir / "images.npy", mmap_mode="r")
    instances = np.load(fold_dir / "instances.npy", mmap_mode="r")
    tissues = np.load(fold_dir / "tissues.npy", mmap_mode="r")

    n = len(indices)
    blur_scores = np.empty(n, dtype=np.float32)
    blood_fracs = np.empty(n, dtype=np.float32)
    rgb_means = np.empty((n, 3), dtype=np.float32)
    rgb_stds = np.empty((n, 3), dtype=np.float32)
    nuc_counts = np.empty(n, dtype=np.int32)
    tissue_ids = np.empty(n, dtype=np.uint8)

    for k, idx in enumerate(indices):
        img_f = np.asarray(images[idx], dtype=np.float32) / 255.0
        gray = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
        blur_scores[k] = float(laplace(gray).var())
        blood_fracs[k] = float(detect_blood_mask(img_f).mean())
        rgb_means[k] = img_f.mean(axis=(0, 1))
        rgb_stds[k] = img_f.std(axis=(0, 1))
        inst = np.asarray(instances[idx])
        nuc_counts[k] = int(inst.max())
        tissue_ids[k] = int(tissues[idx])

    return {
        "blur": blur_scores,
        "blood": blood_fracs,
        "rgb_mean": rgb_means,
        "rgb_std": rgb_stds,
        "nuc_count": nuc_counts,
        "tissue": tissue_ids,
    }


def _audit_fold3_predictions(
    fold3_dir: Path,
    pred_instances_path: Path,
    blur_f3: np.ndarray,
    blood_f3: np.ndarray,
    n_jobs: int = 12,
) -> dict:
    """Measure StarDist segmentation quality by blur quartile and false-positive rate in blood."""
    n = len(blur_f3)

    def _chunk(idxs: np.ndarray):
        images = np.load(fold3_dir / "images.npy", mmap_mode="r")
        gts = np.load(fold3_dir / "instances.npy", mmap_mode="r")
        preds = np.load(pred_instances_path, mmap_mode="r")

        out = []
        blood_px_total = 0
        blood_pred_fg_px = 0
        blood_gt_fg_px = 0
        blood_fp_nuclei = 0
        nonblood_fp_nuclei = 0
        total_pred_nuclei = 0

        for idx in idxs:
            img_f = np.asarray(images[idx], dtype=np.float32) / 255.0
            gt = np.asarray(gts[idx])
            pred = np.asarray(preds[idx])
            tp, fp, fn, s_iou = match_instances_iou(gt, pred, iou_thresh=0.5)
            gt_fg = gt > 0
            pred_fg = pred > 0
            fg_inter = int(np.logical_and(gt_fg, pred_fg).sum())
            out.append((int(idx), tp, fp, fn, s_iou, fg_inter, int(gt_fg.sum()), int(pred_fg.sum())))

            blood_m = detect_blood_mask(img_f)
            b_px = int(blood_m.sum())
            blood_px_total += b_px
            if b_px > 0:
                blood_pred_fg_px += int(np.logical_and(blood_m, pred_fg).sum())
                blood_gt_fg_px += int(np.logical_and(blood_m, gt_fg).sum())

            # Check predicted nuclei whose majority pixels lie inside blood vs. outside
            n_pr = int(pred.max())
            total_pred_nuclei += n_pr
            if n_pr > 0 and b_px > 0:
                for pid in range(1, n_pr + 1):
                    pm = pred == pid
                    if not pm.any():
                        continue
                    # Is it a false positive (no GT overlap > 0.5)? Check simple GT overlap
                    if (gt[pm] > 0).mean() < 0.2:
                        if blood_m[pm].mean() >= 0.35:
                            blood_fp_nuclei += 1
                        else:
                            nonblood_fp_nuclei += 1

        return out, blood_px_total, blood_pred_fg_px, blood_gt_fg_px, blood_fp_nuclei, nonblood_fp_nuclei, total_pred_nuclei

    chunks = np.array_split(np.arange(n), max(n_jobs * 2, 1))
    res = Parallel(n_jobs=n_jobs)(delayed(_chunk)(ch) for ch in chunks)

    patch_stats = {}
    blood_px_tot = blood_pred_px = blood_gt_px = blood_fp = nonblood_fp = total_pr = 0
    for out, bp, bpp, bgp, bfp, nbfp, tpr in res:
        for row in out:
            patch_stats[row[0]] = row[1:]
        blood_px_tot += bp
        blood_pred_px += bpp
        blood_gt_px += bgp
        blood_fp += bfp
        nonblood_fp += nbfp
        total_pr += tpr

    # Quartiles of blur (Q1 = blurriest 25%, Q4 = sharpest 25%)
    q_edges = np.quantile(blur_f3, [0.0, 0.25, 0.50, 0.75, 1.0])
    blur_quartiles = {}
    for q_idx, label in enumerate(["Q1_blurriest", "Q2", "Q3", "Q4_sharpest"]):
        lo, hi = q_edges[q_idx], q_edges[q_idx + 1]
        if q_idx < 3:
            mask = (blur_f3 >= lo) & (blur_f3 < hi)
        else:
            mask = (blur_f3 >= lo) & (blur_f3 <= hi)
        acc = SegmentationMetricsAccumulator()
        for idx in np.flatnonzero(mask):
            tp, fp, fn, s_iou, fg_i, fg_g, fg_p = patch_stats[int(idx)]
            acc.tp += tp
            acc.fp += fp
            acc.fn += fn
            acc.sum_iou += s_iou
            acc.fg_inter += fg_i
            acc.fg_gt += fg_g
            acc.fg_pred += fg_p
        m = acc.compute()
        blur_quartiles[label] = {
            "n_patches": int(mask.sum()),
            "laplacian_var_range": [round(float(lo), 6), round(float(hi), 6)],
            "dice": round(m["dice"], 4),
            "f1_05": round(m["f1_05"], 4),
            "pq": round(m["pq"], 4),
        }

    # High-blood (>5% blood pixels) vs low-blood patches
    blood_groups = {}
    for gname, mask in [("low_blood_lt5pct", blood_f3 < 0.05), ("high_blood_ge5pct", blood_f3 >= 0.05)]:
        acc = SegmentationMetricsAccumulator()
        for idx in np.flatnonzero(mask):
            tp, fp, fn, s_iou, fg_i, fg_g, fg_p = patch_stats[int(idx)]
            acc.tp += tp
            acc.fp += fp
            acc.fn += fn
            acc.sum_iou += s_iou
            acc.fg_inter += fg_i
            acc.fg_gt += fg_g
            acc.fg_pred += fg_p
        m = acc.compute()
        blood_groups[gname] = {
            "n_patches": int(mask.sum()),
            "dice": round(m["dice"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "pq": round(m["pq"], 4),
        }

    return {
        "blur_quartiles": blur_quartiles,
        "blood_groups": blood_groups,
        "blood_pixel_stats": {
            "total_blood_pixels": blood_px_tot,
            "blood_pixel_pct_of_fold3": round(100.0 * blood_px_tot / (n * 256 * 256), 3),
            "pred_fg_rate_inside_blood_pct": round(100.0 * blood_pred_px / max(blood_px_tot, 1), 3),
            "gt_fg_rate_inside_blood_pct": round(100.0 * blood_gt_px / max(blood_px_tot, 1), 3),
            "blood_fp_nuclei": blood_fp,
            "blood_fp_pct_of_all_pred_nuclei": round(100.0 * blood_fp / max(total_pr, 1), 4),
            "total_pred_nuclei": total_pr,
        },
    }


def make_qc_figure(audit: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel 1: Blur Quartiles vs Segmentation Performance
    if audit["fold3_segmentation_qc"] is not None:
        bq = audit["fold3_segmentation_qc"]["blur_quartiles"]
        labels = ["Q1\n(Blurriest)", "Q2", "Q3", "Q4\n(Sharpest)"]
        keys = ["Q1_blurriest", "Q2", "Q3", "Q4_sharpest"]
        pqs = [bq[k]["pq"] for k in keys]
        dices = [bq[k]["dice"] for k in keys]
        x = np.arange(len(labels))
        w = 0.35
        axes[0].bar(x - w / 2, dices, width=w, color="#3b82f6", label="Binary Dice")
        axes[0].bar(x + w / 2, pqs, width=w, color="#10b981", label="bPQ")
        for i, (d, p) in enumerate(zip(dices, pqs)):
            axes[0].text(i - w / 2, d + 0.012, f"{d:.3f}", ha="center", va="bottom", fontsize=8)
            axes[0].text(i + w / 2, p + 0.012, f"{p:.3f}", ha="center", va="bottom", fontsize=8)
        axes[0].set_xticks(x, labels)
        axes[0].set_ylim(0.50, 0.96)
        axes[0].set_ylabel("Score (Test Fold 3)")
        axes[0].set_title("1. Sharpness (Laplacian Var.) vs. StarDist")
        axes[0].legend(loc="lower right")
        axes[0].grid(axis="y", alpha=0.3)

        # Panel 2: Blood-rich vs Low-blood patches
        bg = audit["fold3_segmentation_qc"]["blood_groups"]
        b_stats = audit["fold3_segmentation_qc"]["blood_pixel_stats"]
        g_labels = [
            f"Low Blood (<5%)\n(n={bg['low_blood_lt5pct']['n_patches']})",
            f"High Blood (>=5%)\n(n={bg['high_blood_ge5pct']['n_patches']})",
        ]
        g_keys = ["low_blood_lt5pct", "high_blood_ge5pct"]
        x2 = np.arange(2)
        for offset, metric, col, lbl in [
            (-0.25, "precision", "#2563eb", "Precision"),
            (0.0, "recall", "#f59e0b", "Recall"),
            (0.25, "pq", "#10b981", "bPQ"),
        ]:
            vals = [bg[k][metric] for k in g_keys]
            axes[1].bar(x2 + offset, vals, width=0.23, color=col, label=lbl)
            for i, v in enumerate(vals):
                axes[1].text(i + offset, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        axes[1].set_xticks(x2, g_labels)
        axes[1].set_ylim(0.50, 0.96)
        axes[1].set_title(
            f"2. Blood Artifact Impact\n(Blood FP nuclei: {b_stats['blood_fp_pct_of_all_pred_nuclei']:.2f}% of preds)"
        )
        axes[1].legend(loc="lower right", fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Inter-Organ Color & Nuclear Density Variability (19 organs)
    org = audit["per_organ_variability"]
    names = sorted(org.keys(), key=lambda k: org[k]["nuclei_per_patch_mean"])
    means = [org[k]["nuclei_per_patch_mean"] for k in names]
    stds = [org[k]["nuclei_per_patch_std"] for k in names]
    y_pos = np.arange(len(names))
    axes[2].barh(y_pos, means, xerr=stds, color="#6366f1", alpha=0.85, ecolor="#1e293b", capsize=2)
    axes[2].set_yticks(y_pos, names, fontsize=7.5)
    axes[2].set_xlabel("Nuclei per 256×256 Patch (Mean ± Std)")
    axes[2].set_title("3. Inter-Organ Variability (All 7,901 Patches)")
    axes[2].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PanNuke QC (blur, blood) and inter-organ variability audit")
    parser.add_argument(
        "--pred-instances",
        type=Path,
        default=OUTPUTS_DIR / "segmentation" / "fold3_pred_instances.npy",
    )
    parser.add_argument("--n-jobs", type=int, default=14)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "analysis")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    all_blur, all_blood, all_rgb_m, all_rgb_s, all_nuc, all_tis = [], [], [], [], [], []
    fold3_blur = fold3_blood = None

    for fold_id in [1, 2, 3]:
        fdir = PROCESSED_DATA_DIR / f"fold{fold_id}"
        n = len(np.load(fdir / "tissues.npy", mmap_mode="r"))
        chunks = np.array_split(np.arange(n), max(args.n_jobs * 2, 1))
        parts = Parallel(n_jobs=args.n_jobs)(delayed(_audit_fold_chunk)(fdir, ch) for ch in chunks)
        f_blur = np.concatenate([p["blur"] for p in parts])
        f_blood = np.concatenate([p["blood"] for p in parts])
        f_rgb_m = np.concatenate([p["rgb_mean"] for p in parts])
        f_rgb_s = np.concatenate([p["rgb_std"] for p in parts])
        f_nuc = np.concatenate([p["nuc_count"] for p in parts])
        f_tis = np.concatenate([p["tissue"] for p in parts])

        all_blur.append(f_blur)
        all_blood.append(f_blood)
        all_rgb_m.append(f_rgb_m)
        all_rgb_s.append(f_rgb_s)
        all_nuc.append(f_nuc)
        all_tis.append(f_tis)
        if fold_id == 3:
            fold3_blur, fold3_blood = f_blur, f_blood

    blur = np.concatenate(all_blur)
    blood = np.concatenate(all_blood)
    rgb_m = np.concatenate(all_rgb_m)
    rgb_s = np.concatenate(all_rgb_s)
    nuc = np.concatenate(all_nuc)
    tis = np.concatenate(all_tis)

    # Global variance decomposition (between-organ vs within-organ RGB mean variance)
    total_rgb_var = rgb_m.var(axis=0)
    per_organ = {}
    organ_means = []
    organ_weights = []
    within_var_acc = np.zeros(3, dtype=np.float64)

    for tid, tname in enumerate(TISSUE_NAMES):
        m = tis == tid
        cnt = int(m.sum())
        if cnt == 0:
            continue
        om = rgb_m[m].mean(axis=0)
        ov = rgb_m[m].var(axis=0)
        organ_means.append(om)
        organ_weights.append(cnt)
        within_var_acc += cnt * ov
        per_organ[tname] = {
            "n_patches": cnt,
            "nuclei_per_patch_mean": round(float(nuc[m].mean()), 2),
            "nuclei_per_patch_std": round(float(nuc[m].std()), 2),
            "blur_laplacian_median": round(float(np.median(blur[m])), 6),
            "blood_pct_mean": round(100.0 * float(blood[m].mean()), 3),
            "high_blood_patches_ge5pct": int((blood[m] >= 0.05).sum()),
            "rgb_mean": [round(float(x), 4) for x in om],
            "rgb_std_across_patches": [round(float(x), 4) for x in rgb_m[m].std(axis=0)],
        }

    within_var = within_var_acc / len(rgb_m)
    between_var = np.maximum(total_rgb_var - within_var, 0.0)

    # Fold 3 prediction QC
    f3_qc = None
    if args.pred_instances.exists() and fold3_blur is not None and fold3_blood is not None:
        f3_qc = _audit_fold3_predictions(
            PROCESSED_DATA_DIR / "fold3", args.pred_instances, fold3_blur, fold3_blood, n_jobs=args.n_jobs
        )

    audit = {
        "n_patches_total": int(len(blur)),
        "blur_summary": {
            "p05": round(float(np.percentile(blur, 5)), 6),
            "p25": round(float(np.percentile(blur, 25)), 6),
            "median": round(float(np.median(blur)), 6),
            "p75": round(float(np.percentile(blur, 75)), 6),
            "p95": round(float(np.percentile(blur, 95)), 6),
        },
        "blood_summary": {
            "mean_blood_pct": round(100.0 * float(blood.mean()), 3),
            "patches_ge1pct_blood": int((blood >= 0.01).sum()),
            "patches_ge5pct_blood": int((blood >= 0.05).sum()),
            "patches_ge10pct_blood": int((blood >= 0.10).sum()),
            "max_blood_pct": round(100.0 * float(blood.max()), 2),
        },
        "rgb_variance_decomposition": {
            "total_rgb_var": [round(float(x), 6) for x in total_rgb_var],
            "within_organ_rgb_var": [round(float(x), 6) for x in within_var],
            "between_organ_rgb_var": [round(float(x), 6) for x in between_var],
            "within_organ_share_pct": [round(100.0 * float(w / max(t, 1e-12)), 1) for w, t in zip(within_var, total_rgb_var)],
        },
        "per_organ_variability": per_organ,
        "fold3_segmentation_qc": f3_qc,
    }

    with open(args.out_dir / "quality_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    make_qc_figure(audit, args.out_dir / "qc_blur_blood_variability.png")

    elapsed = time.perf_counter() - t0
    print(f"Quality & Variability Audit finished in {elapsed:.1f}s -> {args.out_dir}")
    print("  Blood summary:", audit["blood_summary"])
    print("  RGB variance within-organ share (%):", audit["rgb_variance_decomposition"]["within_organ_share_pct"])
    if f3_qc:
        print("  Blur quartiles (Fold 3 bPQ):", {k: v["pq"] for k, v in f3_qc["blur_quartiles"].items()})
        print("  Blood groups (Fold 3 bPQ):", {k: v["pq"] for k, v in f3_qc["blood_groups"].items()})
        print("  Blood FP stats:", f3_qc["blood_pixel_stats"])


if __name__ == "__main__":
    main()
