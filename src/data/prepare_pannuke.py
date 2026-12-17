"""Convert raw PanNuke HuggingFace Parquet folds into memory-mappable NumPy arrays.

Each fold is saved under `data/processed/fold{k}/` with:
  - images.npy    : (N, 256, 256, 3) uint8   RGB H&E patches
  - instances.npy : (N, 256, 256)    uint16  0 = background, 1..K = unique nucleus ID
  - classes.npy   : (N, 256, 256)    uint8   0 = background, 1..5 = PanNuke class + 1
  - tissues.npy   : (N,)             uint8   0..18 tissue ID
  - summary.json  : fold statistics (counts, class distribution, etc.)

Total disk footprint across all 3 folds is ~2.9 GB, enabling instant mmap random access
inside PyTorch DataLoaders without decoding PNGs on the fly.
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from src.config import CATEGORY_NAMES, FOLD_FILES, IMAGE_SIZE, PROCESSED_DATA_DIR, TISSUE_NAMES


def decode_row(row: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Decode one PanNuke Parquet row into (image, instance_map, class_map, tissue)."""
    img = np.asarray(Image.open(BytesIO(row["image"]["bytes"])), dtype=np.uint8)
    h, w = img.shape[:2]
    if (h, w) != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Unexpected image shape {img.shape}, expected ({IMAGE_SIZE}, {IMAGE_SIZE}, 3)")

    instance_map = np.zeros((h, w), dtype=np.uint16)
    class_map = np.zeros((h, w), dtype=np.uint8)

    for inst_id, (inst, cat) in enumerate(zip(row["instances"], row["categories"]), start=1):
        mask = np.asarray(Image.open(BytesIO(inst["bytes"])), dtype=bool)
        instance_map[mask] = inst_id
        class_map[mask] = int(cat) + 1  # +1 so 0 stays background

    return img, instance_map, class_map, int(row["tissue"])


def process_fold(fold_id: int, parquet_path: Path, out_dir: Path) -> dict:
    """Decode a full Parquet fold and save compact .npy files."""
    print(f"[Fold {fold_id}] Reading {parquet_path.name}...")
    df = pd.read_parquet(parquet_path)
    n_samples = len(df)

    # Sanity check metadata alignment against src.config
    schema_meta = pq.read_schema(parquet_path).metadata
    if schema_meta and b"huggingface" in schema_meta:
        hf_features = json.loads(schema_meta[b"huggingface"].decode())["info"]["features"]
        assert hf_features["categories"]["feature"]["names"] == CATEGORY_NAMES
        assert hf_features["tissue"]["names"] == TISSUE_NAMES

    images = np.empty((n_samples, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    instances = np.empty((n_samples, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint16)
    classes = np.empty((n_samples, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    tissues = np.empty((n_samples,), dtype=np.uint8)

    n_nuclei_total = 0
    n_empty = 0
    class_counts = np.zeros(len(CATEGORY_NAMES), dtype=np.int64)

    for i in range(n_samples):
        row = df.iloc[i]
        img, inst_map, cls_map, tissue = decode_row(row)
        images[i] = img
        instances[i] = inst_map
        classes[i] = cls_map
        tissues[i] = tissue

        cats = row["categories"]
        n_inst = len(cats)
        n_nuclei_total += n_inst
        if n_inst == 0:
            n_empty += 1
        else:
            for c in cats:
                class_counts[int(c)] += 1

        if (i + 1) % 500 == 0 or (i + 1) == n_samples:
            print(f"  [Fold {fold_id}] Decoded {i + 1}/{n_samples} patches")

    fold_out = out_dir / f"fold{fold_id}"
    fold_out.mkdir(parents=True, exist_ok=True)

    np.save(fold_out / "images.npy", images)
    np.save(fold_out / "instances.npy", instances)
    np.save(fold_out / "classes.npy", classes)
    np.save(fold_out / "tissues.npy", tissues)

    summary = {
        "fold": fold_id,
        "num_images": n_samples,
        "num_empty_images": n_empty,
        "num_nuclei": n_nuclei_total,
        "class_counts": {name: int(class_counts[idx]) for idx, name in enumerate(CATEGORY_NAMES)},
        "binary_counts": {
            "non_neoplastic": int(n_nuclei_total - class_counts[0]),
            "neoplastic": int(class_counts[0]),
        },
    }
    with open(fold_out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[Fold {fold_id}] Saved to {fold_out} "
        f"({n_samples} images, {n_nuclei_total} nuclei, {n_empty} empty)"
    )
    return summary


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_summaries = {}
    for fold_id, parquet_path in sorted(FOLD_FILES.items()):
        if not parquet_path.exists():
            raise FileNotFoundError(f"Missing raw Parquet file: {parquet_path}")
        all_summaries[f"fold{fold_id}"] = process_fold(fold_id, parquet_path, PROCESSED_DATA_DIR)

    meta = {
        "image_size": IMAGE_SIZE,
        "category_names": CATEGORY_NAMES,
        "tissue_names": TISSUE_NAMES,
        "folds": all_summaries,
    }
    with open(PROCESSED_DATA_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nDone! Global metadata written to {PROCESSED_DATA_DIR / 'metadata.json'}")


if __name__ == "__main__":
    main()
