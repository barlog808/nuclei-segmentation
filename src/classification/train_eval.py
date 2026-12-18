"""Train and evaluate the Pathomics -> StandardScaler -> PCA -> SVM classification pipeline.

Runs:
  1. Primary Task (Binary): Neoplastic (tumor) vs Non-Neoplastic
     - Compares LinearSVC, Nystroem-RBF + LinearSVC (full Fold 1), and exact RBF SVC (stratified 20k)
     - Selects best pipeline & C/gamma on Fold 2 (Val), evaluates on Fold 3 (Test Oracle GT)
  2. Bonus Task (5-class): Neoplastic, Inflammatory, Connective, Dead, Epithelial
     - Evaluates Macro-F1, Weighted-F1, Accuracy, per-class F1, and 5x5 confusion matrix on Fold 3
  3. End-to-End Evaluation (Fold 3):
     - Runs the trained PCA + SVM models on StarDist-predicted nuclei (`fold3_pred_features.npz`)
     - Matches predicted instances to GT instances at IoU > 0.5 for exact matched classification metrics
     - Computes class-aware End-to-End Panoptic Quality (Neoplastic PQ, Non-Neoplastic PQ, mean PQ)
     - Generates report-ready figures under `outputs/classification/`
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from src.config import (
    CATEGORY_NAMES,
    CHECKPOINTS_DIR,
    NEOPLASTIC_CLASS_ID,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    SEED,
    TISSUE_NAMES,
)
from src.segmentation.metrics import SegmentationMetricsAccumulator, match_instances_iou


def load_feature_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def stratified_subsample(X: np.ndarray, y: np.ndarray, max_n: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    if len(y) <= max_n:
        return X, y
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    chosen = []
    for c, cnt in zip(classes, counts):
        idx_c = np.flatnonzero(y == c)
        n_take = max(1, int(round(max_n * (cnt / len(y)))))
        chosen.append(rng.choice(idx_c, size=min(n_take, len(idx_c)), replace=False))
    idx = np.concatenate(chosen)
    rng.shuffle(idx)
    return X[idx], y[idx]


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }


def save_pca_plot(X_train: np.ndarray, out_path: Path) -> dict:
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_train)
    pca_full = PCA(random_state=SEED).fit(X_s)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n95 = int(np.searchsorted(cum_var, 0.95) + 1)
    n99 = int(np.searchsorted(cum_var, 0.99) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ks = np.arange(1, len(cum_var) + 1)
    axes[0].bar(ks[:25], pca_full.explained_variance_ratio_[:25] * 100, color="#3b82f6")
    axes[0].set_title("Individual Explained Variance (Top 25 PCs)")
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Explained Variance (%)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(ks, cum_var * 100, linewidth=2, color="#1d4ed8")
    axes[1].axhline(95, color="#dc2626", linestyle="--", label=f"95% variance ({n95} PCs)")
    axes[1].axhline(99, color="#059669", linestyle=":", label=f"99% variance ({n99} PCs)")
    axes[1].axvline(n95, color="#dc2626", linestyle="--", alpha=0.5)
    axes[1].set_title("Cumulative Explained Variance (PCA)")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Variance (%)")
    axes[1].set_ylim(0, 102)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "n_features_raw": int(X_train.shape[1]),
        "n_components_90": n90,
        "n_components_95": n95,
        "n_components_99": n99,
    }


def save_binary_eval_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    out_path: Path,
    title_prefix: str = "Test Fold 3 (Oracle GT)",
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)
    cm = confusion_matrix(y_true, y_pred, normalize="true")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    axes[0].plot(fpr, tpr, linewidth=2, color="#2563eb", label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title(f"{title_prefix} — ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(rec, prec, linewidth=2, color="#059669", label=f"PR-AUC = {pr_auc:.3f}")
    axes[1].set_title(f"{title_prefix} — Precision-Recall")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)

    im = axes[2].imshow(cm, cmap="Blues", vmin=0, vmax=1)
    labels = ["Non-Neoplastic", "Neoplastic"]
    axes[2].set_xticks([0, 1], labels)
    axes[2].set_yticks([0, 1], labels)
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Ground Truth")
    axes[2].set_title(f"{title_prefix} — Confusion Matrix")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > 0.5 else "black"
            axes[2].text(j, i, f"{cm[i, j] * 100:.1f}%", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_multiclass_cm(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 4, 5], normalize="true")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(5), CATEGORY_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(5), CATEGORY_NAMES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    ax.set_title("5-Class Classification — Normalized Confusion Matrix (Test Fold 3)")
    for i in range(5):
        for j in range(5):
            color = "white" if cm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j] * 100:.1f}%", ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_end_to_end(
    fold_id: int,
    pred_instances_path: Path,
    pred_feat_data: dict[str, np.ndarray],
    binary_model: Pipeline,
    multiclass_model: Pipeline,
    binary_thresh: float,
    out_dir: Path,
) -> dict:
    """Evaluate full pipeline: StarDist predictions -> Pathomics -> PCA -> SVM on Test Fold."""
    fold_dir = PROCESSED_DATA_DIR / f"fold{fold_id}"
    images = np.load(fold_dir / "images.npy", mmap_mode="r")
    gt_instances = np.load(fold_dir / "instances.npy", mmap_mode="r")
    gt_classes = np.load(fold_dir / "classes.npy", mmap_mode="r")
    pred_instances = np.load(pred_instances_path, mmap_mode="r")

    X_pred = pred_feat_data["X"]
    patch_ids = pred_feat_data["patch_ids"]
    inst_ids = pred_feat_data["instance_ids"]

    bin_scores = binary_model.decision_function(X_pred)
    bin_preds = (bin_scores >= binary_thresh).astype(np.int32)  # 1 = Neoplastic, 0 = Non-Neoplastic
    mc_preds = multiclass_model.predict(X_pred).astype(np.int32)  # 1..5

    # Group predictions by patch_id for fast O(N_patches) evaluation
    order = np.argsort(patch_ids, kind="mergesort")
    patch_ids_s = patch_ids[order]
    inst_ids_s = inst_ids[order]
    bin_preds_s = bin_preds[order]
    bin_scores_s = bin_scores[order]
    mc_preds_s = mc_preds[order]

    unique_patches, start_idx, counts = np.unique(patch_ids_s, return_index=True, return_counts=True)
    patch_lookup = {int(p): (int(s), int(s + c)) for p, s, c in zip(unique_patches, start_idx, counts)}

    # Accumulators:
    # 1) Matched nuclei classification (pred matched to GT at IoU > 0.5)
    matched_y_bin_true, matched_y_bin_pred, matched_y_bin_score = [], [], []
    matched_y_mc_true, matched_y_mc_pred = [], []

    # 2) Class-aware End-to-End Panoptic Quality (Neoplastic PQ & Non-Neoplastic PQ)
    pq_neo = SegmentationMetricsAccumulator()
    pq_non = SegmentationMetricsAccumulator()
    pq_5cls = {c: SegmentationMetricsAccumulator() for c in range(1, 6)}

    n_patches = len(images)
    showcase_candidates = []

    for p_idx in range(n_patches):
        gt_inst = np.asarray(gt_instances[p_idx])
        gt_cls = np.asarray(gt_classes[p_idx])
        pr_inst = np.asarray(pred_instances[p_idx])

        # Build lookup tables inst_id -> predicted binary / 5-class label for this patch
        max_pr = int(pr_inst.max())
        pr_bin_lut = np.full(max_pr + 1, -1, dtype=np.int32)
        pr_score_lut = np.zeros(max_pr + 1, dtype=np.float32)
        pr_mc_lut = np.zeros(max_pr + 1, dtype=np.int32)
        if p_idx in patch_lookup:
            s, e = patch_lookup[p_idx]
            ids = inst_ids_s[s:e]
            pr_bin_lut[ids] = bin_preds_s[s:e]
            pr_score_lut[ids] = bin_scores_s[s:e]
            pr_mc_lut[ids] = mc_preds_s[s:e]

        # Build per-class GT and Pred instance maps for class-aware PQ
        gt_is_neo = (gt_cls == NEOPLASTIC_CLASS_ID)
        gt_is_non = (gt_cls > 0) & (~gt_is_neo)
        gt_inst_neo = np.where(gt_is_neo, gt_inst, 0)
        gt_inst_non = np.where(gt_is_non, gt_inst, 0)

        pr_bin_map = pr_bin_lut[pr_inst]  # -1 bg, 0 non-neo, 1 neo
        pr_inst_neo = np.where(pr_bin_map == 1, pr_inst, 0)
        pr_inst_non = np.where(pr_bin_map == 0, pr_inst, 0)

        pq_neo.update(gt_inst_neo, pr_inst_neo)
        pq_non.update(gt_inst_non, pr_inst_non)

        pr_mc_map = pr_mc_lut[pr_inst]
        for c in range(1, 6):
            pq_5cls[c].update(np.where(gt_cls == c, gt_inst, 0), np.where(pr_mc_map == c, pr_inst, 0))

        # Exact IoU > 0.5 matching between gt_inst and pr_inst for matched-nuclei classification metrics
        if gt_inst.max() > 0 and max_pr > 0:
            gt_ids = np.unique(gt_inst)
            gt_ids = gt_ids[gt_ids > 0]
            pr_ids = np.unique(pr_inst)
            pr_ids = pr_ids[pr_ids > 0]

            # Compact remapping
            gt_remap = np.zeros(int(gt_inst.max()) + 1, dtype=np.int32)
            gt_remap[gt_ids] = np.arange(1, len(gt_ids) + 1)
            pr_remap = np.zeros(max_pr + 1, dtype=np.int32)
            pr_remap[pr_ids] = np.arange(1, len(pr_ids) + 1)

            g_c = gt_remap[gt_inst]
            p_c = pr_remap[pr_inst]
            stride = len(pr_ids) + 1
            counts_mat = np.bincount(
                g_c.ravel() * stride + p_c.ravel(),
                minlength=(len(gt_ids) + 1) * stride,
            ).reshape(len(gt_ids) + 1, stride)

            inter = counts_mat[1:, 1:].astype(np.float64)
            g_area = counts_mat[1:, :].sum(axis=1, keepdims=True)
            p_area = counts_mat[:, 1:].sum(axis=0, keepdims=True)
            union = g_area + p_area - inter
            iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            g_match, p_match = np.nonzero(iou > 0.5)

            for gi, pi in zip(g_match, p_match):
                orig_g = int(gt_ids[gi])
                orig_p = int(pr_ids[pi])
                if pr_bin_lut[orig_p] < 0:
                    continue
                cls_vals = gt_cls[gt_inst == orig_g]
                nz = cls_vals[cls_vals > 0]
                if nz.size == 0:
                    continue
                true_c = int(np.bincount(nz).argmax())
                matched_y_mc_true.append(true_c)
                matched_y_mc_pred.append(int(pr_mc_lut[orig_p]))
                matched_y_bin_true.append(1 if true_c == NEOPLASTIC_CLASS_ID else 0)
                matched_y_bin_pred.append(int(pr_bin_lut[orig_p]))
                matched_y_bin_score.append(float(pr_score_lut[orig_p]))

        # Collect nice showcase patches containing both tumor & non-tumor nuclei
        if len(showcase_candidates) < 4 and p_idx % 200 == 0:
            n_neo_gt = len(np.unique(gt_inst_neo)) - 1
            n_non_gt = len(np.unique(gt_inst_non)) - 1
            if n_neo_gt >= 4 and n_non_gt >= 4:
                showcase_candidates.append((p_idx, np.asarray(images[p_idx]), gt_cls, pr_inst, pr_bin_map))

    # Fallback if % 200 didn't pick 4 patches
    if len(showcase_candidates) < 4:
        for p_idx in range(0, n_patches, 37):
            gt_inst = np.asarray(gt_instances[p_idx])
            gt_cls = np.asarray(gt_classes[p_idx])
            pr_inst = np.asarray(pred_instances[p_idx])
            if p_idx not in patch_lookup or any(x[0] == p_idx for x in showcase_candidates):
                continue
            gt_is_neo = gt_cls == NEOPLASTIC_CLASS_ID
            gt_is_non = (gt_cls > 0) & (~gt_is_neo)
            if (len(np.unique(np.where(gt_is_neo, gt_inst, 0))) - 1 >= 4) and (
                len(np.unique(np.where(gt_is_non, gt_inst, 0))) - 1 >= 4
            ):
                max_pr = int(pr_inst.max())
                pr_bin_lut = np.full(max_pr + 1, -1, dtype=np.int32)
                s, e = patch_lookup[p_idx]
                pr_bin_lut[inst_ids_s[s:e]] = bin_preds_s[s:e]
                showcase_candidates.append((p_idx, np.asarray(images[p_idx]), gt_cls, pr_inst, pr_bin_lut[pr_inst]))
                if len(showcase_candidates) >= 4:
                    break

    # Save End-to-End visual showcase figure
    if showcase_candidates:
        fig, axes = plt.subplots(len(showcase_candidates), 4, figsize=(16, 3.8 * len(showcase_candidates)))
        if len(showcase_candidates) == 1:
            axes = axes[None, :]

        for r, (p_idx, img, gt_cls, pr_inst, pr_bin_map) in enumerate(showcase_candidates):
            img_f = img.astype(np.float32) / 255.0
            # GT overlay: Red = Neoplastic, Blue = Non-Neoplastic
            gt_ov = img_f.copy()
            gt_neo_m = gt_cls == NEOPLASTIC_CLASS_ID
            gt_non_m = (gt_cls > 0) & (~gt_neo_m)
            gt_ov[gt_neo_m] = 0.5 * gt_ov[gt_neo_m] + 0.5 * np.array([0.92, 0.15, 0.15])
            gt_ov[gt_non_m] = 0.5 * gt_ov[gt_non_m] + 0.5 * np.array([0.15, 0.50, 0.95])

            # StarDist random colors
            rng = np.random.default_rng(42)
            n_pr = int(pr_inst.max())
            cols = rng.uniform(0.25, 1.0, size=(n_pr + 1, 3))
            cols[0] = (0.0, 0.0, 0.0)
            inst_rgb = cols[pr_inst]

            # End-to-End overlay: Red = Pred Neoplastic, Blue = Pred Non-Neoplastic
            e2e_ov = img_f.copy()
            pr_neo_m = pr_bin_map == 1
            pr_non_m = pr_bin_map == 0
            e2e_ov[pr_neo_m] = 0.5 * e2e_ov[pr_neo_m] + 0.5 * np.array([0.92, 0.15, 0.15])
            e2e_ov[pr_non_m] = 0.5 * e2e_ov[pr_non_m] + 0.5 * np.array([0.15, 0.50, 0.95])

            axes[r, 0].imshow(img)
            axes[r, 0].set_title(f"Test #{p_idx} — H&E")
            axes[r, 1].imshow(gt_ov)
            axes[r, 1].set_title("GT (Red=Tumor, Blue=Non-Tumor)")
            axes[r, 2].imshow(inst_rgb)
            axes[r, 2].set_title(f"StarDist Pred ({n_pr} nuclei)")
            axes[r, 3].imshow(e2e_ov)
            axes[r, 3].set_title("End-to-End (StarDist + PCA-SVM)")
            for c in range(4):
                axes[r, c].axis("off")

        plt.tight_layout()
        plt.savefig(out_dir / "end_to_end_showcase.png", dpi=150)
        plt.close(fig)

    y_bin_t = np.array(matched_y_bin_true, dtype=np.int32)
    y_bin_p = np.array(matched_y_bin_pred, dtype=np.int32)
    y_bin_s = np.array(matched_y_bin_score, dtype=np.float32)
    y_mc_t = np.array(matched_y_mc_true, dtype=np.int32)
    y_mc_p = np.array(matched_y_mc_pred, dtype=np.int32)

    m_neo = pq_neo.compute()
    m_non = pq_non.compute()
    m_5cls = {CATEGORY_NAMES[c - 1]: pq_5cls[c].compute()["pq"] for c in range(1, 6)}

    save_binary_eval_plot(
        y_bin_t,
        y_bin_p,
        y_bin_s,
        out_dir / "binary_e2e_roc_pr_cm.png",
        title_prefix="Test Fold 3 (End-to-End StarDist)",
    )

    return {
        "n_matched_nuclei": int(len(y_bin_t)),
        "matched_binary": binary_metrics(y_bin_t, y_bin_p, y_bin_s),
        "matched_5class": {
            "accuracy": float(accuracy_score(y_mc_t, y_mc_p)),
            "macro_f1": float(f1_score(y_mc_t, y_mc_p, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_mc_t, y_mc_p, average="weighted", zero_division=0)),
        },
        "panoptic_binary": {
            "neoplastic_pq": m_neo["pq"],
            "non_neoplastic_pq": m_non["pq"],
            "mean_binary_pq": 0.5 * (m_neo["pq"] + m_non["pq"]),
        },
        "panoptic_5class": {
            "per_class_pq": m_5cls,
            "mPQ": float(np.mean(list(m_5cls.values()))),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & evaluate Pathomics + PCA + SVM pipeline")
    parser.add_argument("--pathomics-dir", type=Path, default=OUTPUTS_DIR / "pathomics")
    parser.add_argument("--pred-instances", type=Path, default=OUTPUTS_DIR / "segmentation" / "fold3_pred_instances.npy")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "classification")
    parser.add_argument("--ckpt-dir", type=Path, default=CHECKPOINTS_DIR)
    parser.add_argument("--pca-var", type=float, default=0.95)
    parser.add_argument("--nystroem-components", type=int, default=1500)
    parser.add_argument(
        "--refit-train-val",
        action="store_true",
        help="After selecting best model on Fold 2, refit final binary & 5-class SVMs on Fold 1 + Fold 2 before Test Fold 3",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    f1 = load_feature_npz(args.pathomics_dir / "fold1_gt_features.npz")
    f2 = load_feature_npz(args.pathomics_dir / "fold2_gt_features.npz")
    f3 = load_feature_npz(args.pathomics_dir / "fold3_gt_features.npz")

    X_train, y_bin_train, y_mc_train = f1["X"], f1["y_binary"], f1["y_multiclass"]
    X_val, y_bin_val, y_mc_val = f2["X"], f2["y_binary"], f2["y_multiclass"]
    X_test, y_bin_test, y_mc_test = f3["X"], f3["y_binary"], f3["y_multiclass"]
    tissues_test = f3["tissues"]

    print(f"Loaded Pathomics features -> Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")

    # 1. PCA variance analysis
    pca_info = save_pca_plot(X_train, args.out_dir / "pca_variance.png")
    print(f"PCA summary: {pca_info}")

    # 2. Primary Task: Binary Classification (Neoplastic vs Non-Neoplastic)
    print("\n=== PRIMARY TASK: Binary Classification (Neoplastic vs Non-Neoplastic) ===")
    candidates: list[tuple[str, Pipeline, bool]] = [
        (
            "PCA+LinearSVC (C=1.0)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=args.pca_var, random_state=SEED)),
                ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=5000)),
            ]),
            False,
        ),
        (
            f"PCA+Nystroem({args.nystroem_components},g=0.02)+LinearSVC(C=1.0)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=args.pca_var, random_state=SEED)),
                ("rbf", Nystroem(kernel="rbf", gamma=0.02, n_components=args.nystroem_components, random_state=SEED)),
                ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=5000)),
            ]),
            False,
        ),
        (
            f"PCA+Nystroem({args.nystroem_components},g=0.05)+LinearSVC(C=1.0)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=args.pca_var, random_state=SEED)),
                ("rbf", Nystroem(kernel="rbf", gamma=0.05, n_components=args.nystroem_components, random_state=SEED)),
                ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=5000)),
            ]),
            False,
        ),
        (
            f"PCA+Nystroem({args.nystroem_components},g=0.02)+LinearSVC(C=5.0)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=args.pca_var, random_state=SEED)),
                ("rbf", Nystroem(kernel="rbf", gamma=0.02, n_components=args.nystroem_components, random_state=SEED)),
                ("svm", LinearSVC(C=5.0, class_weight="balanced", random_state=SEED, max_iter=5000)),
            ]),
            False,
        ),
        (
            "PCA+ExactRBF-SVC(C=2.0, 20k strat)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=args.pca_var, random_state=SEED)),
                ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", random_state=SEED)),
            ]),
            True,
        ),
    ]

    X_sub, y_sub = stratified_subsample(X_train, y_bin_train, max_n=20000, seed=SEED)
    val_comparisons = []
    best_model = None
    best_name = ""
    best_val_f1 = -1.0
    best_thresh = 0.0

    for name, pipe, use_sub in candidates:
        t0 = time.perf_counter()
        if use_sub:
            pipe.fit(X_sub, y_sub)
        else:
            pipe.fit(X_train, y_bin_train)
        fit_s = time.perf_counter() - t0

        val_scores = pipe.decision_function(X_val)
        val_preds_0 = (val_scores >= 0.0).astype(np.int32)
        m0 = binary_metrics(y_bin_val, val_preds_0, val_scores)

        # Tune decision threshold on Val to maximize F1
        ths = np.linspace(-0.8, 0.8, 33)
        f1s = [f1_score(y_bin_val, (val_scores >= th).astype(np.int32), zero_division=0) for th in ths]
        opt_idx = int(np.argmax(f1s))
        opt_th = float(ths[opt_idx])
        m_opt = binary_metrics(y_bin_val, (val_scores >= opt_th).astype(np.int32), val_scores)

        print(
            f"  {name:52s} ({fit_s:4.1f}s) | Val ROC-AUC={m0['roc_auc']:.4f} | "
            f"F1@0={m0['f1']:.4f} | F1@opt({opt_th:+.2f})={m_opt['f1']:.4f} Acc={m_opt['accuracy']:.4f}"
        )
        val_comparisons.append({"name": name, "fit_s": round(fit_s, 2), "val_at_0": m0, "opt_thresh": opt_th, "val_at_opt": m_opt})

        if m_opt["f1"] > best_val_f1:
            best_val_f1 = m_opt["f1"]
            best_model = pipe
            best_name = name
            best_thresh = opt_th

    assert best_model is not None
    print(f"\nSelected best binary model: {best_name} (threshold={best_thresh:+.2f})")

    if args.refit_train_val:
        X_train_full = np.concatenate([X_train, X_val], axis=0)
        y_bin_full = np.concatenate([y_bin_train, y_bin_val], axis=0)
        print(f"Refitting selected binary model on Fold 1 + Fold 2 ({X_train_full.shape[0]} nuclei)...")
        t0 = time.perf_counter()
        best_model.fit(X_train_full, y_bin_full)
        print(f"  Refit done in {time.perf_counter() - t0:.1f}s")

    # Evaluate best binary model on Test Fold 3 (Oracle GT)
    test_scores = best_model.decision_function(X_test)
    test_preds = (test_scores >= best_thresh).astype(np.int32)
    test_bin_metrics = binary_metrics(y_bin_test, test_preds, test_scores)
    print(
        f"ORACLE TEST (Fold 3 Binary) -> Acc={test_bin_metrics['accuracy']:.4f} | "
        f"Prec={test_bin_metrics['precision']:.4f} | Rec={test_bin_metrics['recall']:.4f} | "
        f"F1={test_bin_metrics['f1']:.4f} | ROC-AUC={test_bin_metrics['roc_auc']:.4f} | PR-AUC={test_bin_metrics['pr_auc']:.4f}"
    )

    save_binary_eval_plot(
        y_bin_test, test_preds, test_scores, args.out_dir / "binary_oracle_roc_pr_cm.png", title_prefix="Test Fold 3 (Oracle GT)"
    )

    # Per-tissue binary performance on Test Fold 3
    per_tissue = {}
    for t_id, t_name in enumerate(TISSUE_NAMES):
        m_t = tissues_test == t_id
        if m_t.sum() < 20 or len(np.unique(y_bin_test[m_t])) < 2:
            continue
        per_tissue[t_name] = {
            "n_nuclei": int(m_t.sum()),
            "neoplastic_pct": round(100.0 * float(y_bin_test[m_t].mean()), 1),
            **binary_metrics(y_bin_test[m_t], test_preds[m_t], test_scores[m_t]),
        }

    joblib.dump({"model": best_model, "threshold": best_thresh, "name": best_name}, args.ckpt_dir / "pathomics_pca_svm_binary.joblib")

    # 3. Bonus Task: 5-Class Classification
    print("\n=== BONUS TASK: 5-Class Classification (PanNuke) ===")
    t0 = time.perf_counter()
    mc_model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=args.pca_var, random_state=SEED)),
        ("rbf", Nystroem(kernel="rbf", gamma=0.02, n_components=args.nystroem_components, random_state=SEED)),
        ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=5000)),
    ])
    mc_X_fit = np.concatenate([X_train, X_val], axis=0) if args.refit_train_val else X_train
    mc_y_fit = np.concatenate([y_mc_train, y_mc_val], axis=0) if args.refit_train_val else y_mc_train
    mc_model.fit(mc_X_fit, mc_y_fit)
    mc_fit_s = time.perf_counter() - t0
    mc_test_preds = mc_model.predict(X_test)
    mc_report = classification_report(
        y_mc_test, mc_test_preds, labels=[1, 2, 3, 4, 5], target_names=CATEGORY_NAMES, output_dict=True, zero_division=0
    )
    print(
        f"ORACLE TEST (Fold 3 5-Class, fit {mc_fit_s:.1f}s) -> "
        f"Acc={mc_report['accuracy']:.4f} | Macro-F1={mc_report['macro avg']['f1-score']:.4f} | "
        f"Weighted-F1={mc_report['weighted avg']['f1-score']:.4f}"
    )
    for cname in CATEGORY_NAMES:
        c = mc_report[cname]
        print(f"  {cname:15s}: Prec={c['precision']:.3f} Rec={c['recall']:.3f} F1={c['f1-score']:.3f} (n={int(c['support'])})")

    save_multiclass_cm(y_mc_test, mc_test_preds, args.out_dir / "multiclass_oracle_cm.png")
    joblib.dump({"model": mc_model, "classes": CATEGORY_NAMES}, args.ckpt_dir / "pathomics_pca_svm_5class.joblib")

    # 4. End-to-End Evaluation (StarDist Fold 3 -> Pathomics -> PCA -> SVM)
    e2e_results = None
    pred_feat_path = args.pathomics_dir / "fold3_pred_features.npz"
    if pred_feat_path.exists() and args.pred_instances.exists():
        print("\n=== END-TO-END EVALUATION (Fold 3: StarDist -> Pathomics -> PCA -> SVM) ===")
        pred_feat_data = load_feature_npz(pred_feat_path)
        e2e_results = evaluate_end_to_end(
            fold_id=3,
            pred_instances_path=args.pred_instances,
            pred_feat_data=pred_feat_data,
            binary_model=best_model,
            multiclass_model=mc_model,
            binary_thresh=best_thresh,
            out_dir=args.out_dir,
        )
        mb = e2e_results["matched_binary"]
        pb = e2e_results["panoptic_binary"]
        p5 = e2e_results["panoptic_5class"]
        print(
            f"E2E Matched Nuclei (n={e2e_results['n_matched_nuclei']}) Binary -> "
            f"Acc={mb['accuracy']:.4f} | F1={mb['f1']:.4f} | ROC-AUC={mb['roc_auc']:.4f}"
        )
        print(
            f"E2E Class-Aware Panoptic (Binary) -> "
            f"Neoplastic PQ={pb['neoplastic_pq']:.4f} | Non-Neoplastic PQ={pb['non_neoplastic_pq']:.4f} | "
            f"Mean Binary PQ={pb['mean_binary_pq']:.4f}"
        )
        print(
            f"E2E Class-Aware Panoptic (5-Class) -> mPQ={p5['mPQ']:.4f} | per-class={p5['per_class_pq']}"
        )

    results = {
        "pca": pca_info,
        "binary_val_comparisons": val_comparisons,
        "binary_selected_model": best_name,
        "binary_threshold": best_thresh,
        "binary_oracle_test": test_bin_metrics,
        "binary_oracle_per_tissue": per_tissue,
        "multiclass_oracle_test": {
            "accuracy": mc_report["accuracy"],
            "macro_f1": mc_report["macro avg"]["f1-score"],
            "weighted_f1": mc_report["weighted avg"]["f1-score"],
            "per_class": {c: mc_report[c] for c in CATEGORY_NAMES},
        },
        "end_to_end_test": e2e_results,
    }
    with open(args.out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll classification results & figures saved to {args.out_dir}")


if __name__ == "__main__":
    main()
