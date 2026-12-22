# Nuclei Instance Segmentation & Classification (PanNuke)

End-to-end machine learning pipeline for **2D nuclei instance segmentation and tumor classification** in H&E histopathological images using the **PanNuke** dataset (7,901 patches of 256×256 px across 19 tissues, 189,744 annotated nuclei).

The pipeline combines:
1. **Custom PyTorch StarDist-inspired Residual U-Net** (8.33M parameters, 32 radial rays, mixed-precision `fp16`) for 2D nuclei instance segmentation.
2. **Computational Pathology (Pathomics)** feature extraction (51 interpretable features per nucleus across morphology, H&E optical-density stain deconvolution, perinuclear ring context, rotation-invariant GLCM texture, and local spatial architecture).
3. **StandardScaler → PCA → RBF-Kernel SVM (`Nystroem + LinearSVC`)** for primary binary tumor classification (*Neoplastic* vs *Non-Neoplastic*) and bonus 5-class PanNuke classification (*Neoplastic*, *Inflammatory*, *Connective*, *Dead*, *Epithelial*).

---

## Pipeline Overview

```text
H&E Patch (256×256×3)
   │
   ▼
[Block 1] StarDist Residual U-Net (PyTorch, CUDA fp16)
   ├── prob map (1×256×256)  ──┐
   └── dist map (32×256×256) ──┴──► Peak Detection + Polygon NMS ──► pred_instance_map
                                                                            │
   ┌────────────────────────────────────────────────────────────────────────┘
   ▼
[Block 2] Pathomics Extractor (51 features/nucleus, parallelized)
   ├── Morphology (13)       : area, axes, aspect ratio, eccentricity, solidity, circularity, Hu moments
   ├── Color & H&E (18)      : RGB stats + Ruifrok-Johnston Hematoxylin/Eosin optical density
   ├── Perinuclear Ring (6)  : 4-px cytoplasmic halo RGB, H/E, and H nuclear-cytoplasmic contrast
   ├── Texture (8)           : 16-level GLCM (4 angles), Shannon entropy, Sobel gradient
   └── Spatial Context (6)   : NN1/NN3 distances, local crowding (30/60 px), local area ratio
   │
   ▼
StandardScaler ──► PCA (95% var → 17 PCs) ──► Nystroem RBF + LinearSVC ──► pred_class_map
```

---

## Repository Structure

```text
nuclei-segmentation/
├── data/
│   ├── raw/                             # Raw PanNuke HuggingFace Parquet folds (gitignored)
│   └── processed/                       # Memory-mappable .npy arrays per fold (gitignored, ~2.9 GB)
├── notebooks/
│   ├── 01_explore_pannuke.ipynb         # Dataset anatomy, instance_map & class_map visualization
│   ├── 02_results_and_analysis.ipynb    # Quantitative results, per-organ & PCA analysis
│   └── 03_train_colab.ipynb             # Google Colab Pro runner (A100/L4, 120 epochs, Drive backup)
├── reports/                             # Project Proposal, Progress Report (PDF & LaTeX), instructions
├── src/
│   ├── config.py                        # Paths, class/tissue labels, split defaults, N_RAYS
│   ├── data/
│   │   ├── prepare_pannuke.py           # Parquet -> compact .npy (images, instances, classes, tissues)
│   │   ├── stardist_targets.py          # Normalized EDT (prob) & vectorized 32-ray distances (dist)
│   │   └── dataset.py                   # Memory-mapped PyTorch Dataset + RAM-cached exact D4 transforms
│   ├── segmentation/
│   │   ├── baseline_kmeans.py           # Unsupervised K-Means RGB clustering baseline
│   │   ├── model.py                     # StarDistUNet (Residual U-Net, dual prob/dist heads)
│   │   ├── losses.py                    # BCE(prob) + prob-weighted L1(dist)
│   │   ├── postprocess.py               # Peak local max + polygon IoU NMS -> instance_map
│   │   ├── metrics.py                   # Binary Dice, Precision/Recall/F1@0.5, DQ, SQ, PQ
│   │   ├── train.py                     # Mixed-precision training (--resume, --val-ratio, --cache-targets)
│   │   └── tune_thresholds.py           # Grid search (prob_thresh, nms_thresh) on Val + Fold 3 inference
│   ├── pathomics/
│   │   ├── features.py                  # 51-feature per-nucleus Pathomics extractor
│   │   └── extract.py                   # Parallel extraction for GT folds and StarDist predictions
│   ├── classification/
│   │   ├── train_eval.py                # PCA + SVM model selection, Oracle & End-to-End evaluation
│   │   └── ablation.py                  # 5-family Pathomics ablation (Single-family & LOFO)
│   └── analysis/
│       └── quality_audit.py             # Blur (Laplacian), blood-artifact FP rate & inter-organ variance
├── checkpoints/                         # Saved PyTorch & scikit-learn models (gitignored)
├── outputs/                             # Metrics JSONs, plots, predicted masks (gitignored)
└── requirements.txt
```

---

## Reproducing the Pipeline

### 1. Environment Setup
```bash
python3 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. Preprocess PanNuke Parquet Folds
Place `fold{1,2,3}-00000-of-00001.parquet` in `data/raw/`, then run:
```bash
.venv/bin/python -m src.data.prepare_pannuke
```

### 3. Train & Tune StarDist Segmentation (Block 1)
Split: **Train = Fold 1** (2,656 patches), **Val = Fold 2** (2,523 patches), **Test = Fold 3** (2,722 patches).
```bash
# Train Residual StarDist U-Net (RTX 3060 Laptop 6GB, fp16, ~65 min for 35 epochs)
.venv/bin/python -m src.segmentation.train --epochs 35 --batch-size 16 --num-workers 8

# Tune (prob_thresh, nms_thresh) on Fold 2 and export Fold 3 predicted instance maps
.venv/bin/python -m src.segmentation.tune_thresholds
```

### 4. Extract Pathomics Features & Train PCA + SVM (Block 2)
```bash
# Extract 51 Pathomics features for Fold 1/2/3 (GT) and Fold 3 (StarDist predictions)
.venv/bin/python -m src.pathomics.extract --n-jobs 14

# Run PCA analysis, SVM selection on Fold 2, and Oracle + End-to-End evaluation on Fold 3
.venv/bin/python -m src.classification.train_eval
```

### 5. Quality Control & Pathomics Ablation Analyses
```bash
# Audit blur (Laplacian variance), blood-artifact FP rate, and 19-organ RGB/density variance
.venv/bin/python -m src.analysis.quality_audit --n-jobs 14

# Run 5-family Pathomics ablation (Single-Family & Leave-One-Family-Out)
.venv/bin/python -m src.classification.ablation --nystroem-components 1000
```

---

## Results on Held-Out Test Set (PanNuke Fold 3 — 2,722 patches, 66,405 nuclei)

### Block 1 — 2D Instance Segmentation (Baseline vs. StarDist Residual U-Net)
| Model / Training Setting | Binary Dice | Precision | Recall | F1@0.5 (DQ) | SQ | **bPQ** |
|---|---:|---:|---:|---:|---:|---:|
| K-Means RGB Baseline (`K=2` + connected components) | 0.5147 | 0.0812 | 0.2275 | 0.1197 | 0.7353 | 0.0880 |
| StarDist U-Net — Fold 1, 35 ep (default `0.50 / 0.35`) | 0.8373 | 0.8594 | 0.7720 | 0.8134 | 0.8185 | 0.6658 |
| StarDist U-Net — Fold 1, 35 ep (Val-tuned `0.45 / 0.25`) | 0.8389 | 0.8447 | 0.7951 | 0.8191 | 0.8158 | 0.6682 |
| StarDist U-Net — Fold 1+2, continued 65 ep (default) | 0.8461 | 0.8500 | 0.7991 | 0.8237 | 0.8236 | 0.6784 |
| **StarDist U-Net — Fold 1+2, 120 ep Colab Pro (tuned `0.50 / 0.25`)** | **0.8479** | **0.8517** | **0.8062** | **0.8284** | **0.8276** | **0.6855** |

*(GT → StarDist targets → NMS round-trip upper bound on 100 patches: Dice = 0.9837, F1@0.5 = 0.9942, PQ = 0.9583.)*

### Block 2 — Classification (Pathomics 51 features → PCA 17 PCs → Nystroem-RBF + LinearSVC)

**Validation model comparison (Fold 2, Binary *Neoplastic* vs *Non-Neoplastic*):**
| Pipeline | Fit Time | Val ROC-AUC | Val F1 | Val Accuracy |
|---|---:|---:|---:|---:|
| `StandardScaler → PCA(0.95) → LinearSVC(C=1.0)` | 0.1 s | 0.8075 | 0.6809 | 72.4% |
| `StandardScaler → PCA(0.95) → Exact RBF SVC (20k strat)` | 5.3 s | 0.8815 | 0.7550 | 80.0% |
| **`StandardScaler → PCA(0.95) → Nystroem(1500, γ=0.02) → LinearSVC(C=5.0)`** | 55.1 s | **0.8915** | **0.7630** | **81.5%** |

**Final Test Evaluation (Fold 3 — Fold 1 vs. Fold 1+2 120-epoch Colab Pro End-to-End):**
| Evaluation Mode | Accuracy | Precision | Recall | F1 | ROC-AUC | Panoptic Quality |
|---|---:|---:|---:|---:|---:|---:|
| Binary — Oracle GT (Fold 1 train, 66,405 nuclei) | 81.1% | 0.7713 | 0.7915 | 0.7813 | 0.8886 | — |
| Binary — End-to-End (Fold 1, 52,998 matched) | 82.2% | 0.7773 | 0.8209 | 0.7985 | 0.9016 | Mean Binary PQ = 0.5504 |
| **Binary — End-to-End (Fold 1+2 120ep, 53,739 matched)** | **82.4%** | **0.7797** | **0.8213** | **0.8000** | **0.9036** | **Mean Binary PQ = 0.5652** (`Neo: 0.559`, `Non-Neo: 0.571`) |
| 5-Class Bonus — End-to-End (Fold 1, 35ep) | 70.4% | — | — | Macro 0.6128 / Weighted 0.7079 | — | `mPQ = 0.4056` |
| **5-Class Bonus — End-to-End (Fold 1+2, 120ep)** | **71.1%** | — | — | **Macro 0.6225 / Weighted 0.7155** | — | **`mPQ = 0.4234`** |

**5-Class Per-Class End-to-End PQ (Fold 1+2 120ep on Test Fold 3):**
- **Neoplastic**: `0.5535` | **Inflammatory**: `0.5361` | **Epithelial**: `0.4438` | **Connective**: `0.4060` | **Dead** (1.5% of dataset): `0.1777`

### Additional Scientific Audits (QC, Variability & Pathomics Ablation)
- **Blood / Erythrocyte Robustness**: Only **110 / 62,745 (`0.18%`)** predicted nuclei are false positives inside blood/eosin-dominant regions, and blood-rich patches (`>=5%`) achieve `bPQ = 0.6844` vs `0.6589` on low-blood patches.
- **Blur Robustness (Laplacian Variance)**: `bPQ = 0.6760` on sharpest quartile (`Q4`) vs `0.6637` on blurriest quartile (`Q1`) — only `-1.23 pts` degradation.
- **Dataset Variability**: **60.5%–81.7%** of RGB variance across all 7,901 patches is within-organ (reflecting multi-patient and multi-center diversity across 19 organs).
- **Pathomics 5-Family Ablation (Fold 1 → Test Fold 3)**: Every family contributes positively (`Full 51`: ROC-AUC `0.8862` vs best single family `Perinuclear Ring`: `0.7774`). Leave-One-Family-Out drops: w/o **Perinuclear Ring** (`-2.72 pts`), w/o **Chromatin Texture** (`-1.89 pts`), w/o **Spatial Context** (`-1.65 pts`), w/o **Color & H&E** (`-1.17 pts`), w/o **Morphology** (`-0.95 pts`).
