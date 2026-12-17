"""Central configuration for paths, labels, and pipeline defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

FOLD_FILES = {
    1: RAW_DATA_DIR / "fold1-00000-of-00001.parquet",
    2: RAW_DATA_DIR / "fold2-00000-of-00001.parquet",
    3: RAW_DATA_DIR / "fold3-00000-of-00001.parquet",
}

# Standard PanNuke split: train on fold 1, validate on fold 2, test on fold 3
# (can also be rotated for 3-fold cross-validation)
DEFAULT_TRAIN_FOLDS = (1,)
DEFAULT_VAL_FOLDS = (2,)
DEFAULT_TEST_FOLDS = (3,)

IMAGE_SIZE = 256

# PanNuke class labels (in class_map, 0 is background and class k is stored as k + 1)
CATEGORY_NAMES = [
    "Neoplastic",    # class_map = 1 (binary target = 1: tumor)
    "Inflammatory",  # class_map = 2 (binary target = 0)
    "Connective",    # class_map = 3 (binary target = 0)
    "Dead",          # class_map = 4 (binary target = 0)
    "Epithelial",    # class_map = 5 (binary target = 0)
]

NEOPLASTIC_CLASS_ID = 1  # Value inside class_map corresponding to Neoplastic

TISSUE_NAMES = [
    "Adrenal Gland",
    "Bile Duct",
    "Bladder",
    "Breast",
    "Cervix",
    "Colon",
    "Esophagus",
    "Head & Neck",
    "Kidney",
    "Liver",
    "Lung",
    "Ovarian",
    "Pancreatic",
    "Prostate",
    "Skin",
    "Stomach",
    "Testis",
    "Thyroid",
    "Uterus",
]

# StarDist defaults
N_RAYS = 32
SEED = 42
