"""Pathomics Feature-Family Ablation Study (Single-Family & Leave-One-Family-Out).

Quantifies the contribution of each of the 5 Pathomics feature families on Test Fold 3
for binary tumor classification (Neoplastic vs. Non-Neoplastic):
  1. Morphology (13)
  2. Color & H&E Stain (18)
  3. Perinuclear Ring (6)
  4. Chromatin Texture (8)
  5. Spatial Context (6)

Outputs:
  - outputs/analysis/pathomics_ablation.json
  - outputs/analysis/pathomics_ablation.png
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
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import OUTPUTS_DIR, SEED

FAMILIES: dict[str, tuple[str, ...]] = {
    "Morphology": ("morph_",),
    "Color & H&E": ("rgb_", "hed_"),
    "Perinuclear Ring": ("ring_",),
    "Chromatin Texture": ("tex_",),
    "Spatial Context": ("spatial_",),
}


def build_pipeline(n_features: int, nystroem_components: int = 1000) -> Pipeline:
    steps = [("scaler", StandardScaler())]
    if n_features > 10:
        steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
    steps.append(("rbf", Nystroem(kernel="rbf", gamma=0.02, n_components=nystroem_components, random_state=SEED)))
    steps.append(("svm", LinearSVC(C=5.0, class_weight="balanced", random_state=SEED, max_iter=5000)))
    return Pipeline(steps)


def eval_subset(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    cols: list[int],
    nystroem_components: int,
) -> dict[str, float]:
    t0 = time.perf_counter()
    pipe = build_pipeline(len(cols), nystroem_components=nystroem_components)
    pipe.fit(X_tr[:, cols], y_tr)
    scores = pipe.decision_function(X_te[:, cols])
    preds = (scores >= 0.0).astype(np.int32)
    return {
        "n_features": len(cols),
        "accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "f1": round(float(f1_score(y_te, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_te, scores)), 4),
        "fit_s": round(time.perf_counter() - t0, 1),
    }


def make_ablation_figure(results: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    full_auc = results["full_51"]["roc_auc"]
    full_f1 = results["full_51"]["f1"]

    # Panel 1: Single-family performance
    sf = results["single_family"]
    names = sorted(sf.keys(), key=lambda k: sf[k]["roc_auc"])
    aucs = [sf[k]["roc_auc"] for k in names]
    f1s = [sf[k]["f1"] for k in names]
    y = np.arange(len(names))
    h = 0.36
    axes[0].barh(y + h / 2, aucs, height=h, color="#2563eb", label="ROC-AUC")
    axes[0].barh(y - h / 2, f1s, height=h, color="#10b981", label="F1-score")
    axes[0].axvline(full_auc, color="#1d4ed8", linestyle="--", alpha=0.7, label=f"Full 51 ROC-AUC ({full_auc:.3f})")
    axes[0].axvline(full_f1, color="#047857", linestyle=":", alpha=0.7, label=f"Full 51 F1 ({full_f1:.3f})")
    for i, (a, f) in enumerate(zip(aucs, f1s)):
        axes[0].text(a + 0.005, i + h / 2, f"{a:.3f}", va="center", fontsize=8)
        axes[0].text(f + 0.005, i - h / 2, f"{f:.3f}", va="center", fontsize=8)
    axes[0].set_yticks(y, [f"{k} ({sf[k]['n_features']})" for k in names])
    axes[0].set_xlim(0.55, 0.96)
    axes[0].set_xlabel("Score (Test Fold 3)")
    axes[0].set_title("Single Feature Family Alone")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(axis="x", alpha=0.3)

    # Panel 2: Leave-One-Family-Out (ROC-AUC drop when removed)
    lofo = results["leave_one_family_out"]
    names_l = sorted(lofo.keys(), key=lambda k: full_auc - lofo[k]["roc_auc"])
    drops_auc = [(full_auc - lofo[k]["roc_auc"]) * 100.0 for k in names_l]
    drops_f1 = [(full_f1 - lofo[k]["f1"]) * 100.0 for k in names_l]
    y2 = np.arange(len(names_l))
    axes[1].barh(y2 + h / 2, drops_auc, height=h, color="#dc2626", label="Δ ROC-AUC (pts)")
    axes[1].barh(y2 - h / 2, drops_f1, height=h, color="#f59e0b", label="Δ F1 (pts)")
    for i, (da, df_) in enumerate(zip(drops_auc, drops_f1)):
        axes[1].text(max(da, 0) + 0.08, i + h / 2, f"-{da:.2f}", va="center", fontsize=8)
        axes[1].text(max(df_, 0) + 0.08, i - h / 2, f"-{df_:.2f}", va="center", fontsize=8)
    axes[1].set_yticks(y2, [f"w/o {k}" for k in names_l])
    axes[1].set_xlabel("Performance Drop When Family Is Removed (percentage points)")
    axes[1].set_title("Leave-One-Family-Out (LOFO) Impact")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pathomics 5-family ablation study")
    parser.add_argument("--pathomics-dir", type=Path, default=OUTPUTS_DIR / "pathomics")
    parser.add_argument("--nystroem-components", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "analysis")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    f1 = np.load(args.pathomics_dir / "fold1_gt_features.npz", allow_pickle=False)
    f3 = np.load(args.pathomics_dir / "fold3_gt_features.npz", allow_pickle=False)
    X_tr, y_tr = f1["X"], f1["y_binary"]
    X_te, y_te = f3["X"], f3["y_binary"]
    feat_names = [str(n) for n in f1["feature_names"]]

    fam_cols: dict[str, list[int]] = {}
    for fam, prefixes in FAMILIES.items():
        fam_cols[fam] = [i for i, n in enumerate(feat_names) if n.startswith(prefixes)]

    all_cols = list(range(len(feat_names)))
    print(f"Running Pathomics Ablation (Train Fold 1: {X_tr.shape[0]} nuclei -> Test Fold 3: {X_te.shape[0]} nuclei)...")

    full_res = eval_subset(X_tr, y_tr, X_te, y_te, all_cols, args.nystroem_components)
    print(f"  [Full 51 features]        ROC-AUC={full_res['roc_auc']:.4f} | F1={full_res['f1']:.4f} | Acc={full_res['accuracy']:.4f} ({full_res['fit_s']}s)")

    single_res = {}
    for fam, cols in fam_cols.items():
        r = eval_subset(X_tr, y_tr, X_te, y_te, cols, args.nystroem_components)
        single_res[fam] = r
        print(f"  [Only {fam:18s}] ROC-AUC={r['roc_auc']:.4f} | F1={r['f1']:.4f} | Acc={r['accuracy']:.4f} ({r['fit_s']}s)")

    lofo_res = {}
    for fam, cols in fam_cols.items():
        keep = [i for i in all_cols if i not in cols]
        r = eval_subset(X_tr, y_tr, X_te, y_te, keep, args.nystroem_components)
        lofo_res[fam] = r
        d_auc = (full_res["roc_auc"] - r["roc_auc"]) * 100.0
        print(f"  [w/o  {fam:18s}] ROC-AUC={r['roc_auc']:.4f} (Δ={-d_auc:+.2f} pts) | F1={r['f1']:.4f} ({r['fit_s']}s)")

    out = {"full_51": full_res, "single_family": single_res, "leave_one_family_out": lofo_res}
    with open(args.out_dir / "pathomics_ablation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    make_ablation_figure(out, args.out_dir / "pathomics_ablation.png")
    print(f"Saved ablation results and plot to {args.out_dir}")


if __name__ == "__main__":
    main()
