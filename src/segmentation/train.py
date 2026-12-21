"""Train and evaluate the StarDist-inspired 2D Residual U-Net on preprocessed PanNuke folds.

Example usage:
  # Quick smoke test
  .venv/bin/python -m src.segmentation.train --epochs 2 --max-train-samples 64 --max-val-samples 32 --max-test-samples 32

  # Full training (Train=Fold1, Val=Fold2, Test=Fold3) on RTX 3060 (~12-15 min)
  .venv/bin/python -m src.segmentation.train --epochs 40 --batch-size 16 --num-workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.config import (
    CHECKPOINTS_DIR,
    DEFAULT_TEST_FOLDS,
    DEFAULT_TRAIN_FOLDS,
    DEFAULT_VAL_FOLDS,
    N_RAYS,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    SEED,
)
from src.data.dataset import PanNukeStarDistDataset
from src.segmentation.losses import StarDistLoss
from src.segmentation.metrics import SegmentationMetricsAccumulator
from src.segmentation.model import StarDistUNet
from src.segmentation.postprocess import stardist_to_instances


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_subset(dataset: PanNukeStarDistDataset, max_samples: int | None):
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    return Subset(dataset, list(range(max_samples)))


def build_internal_val_split(
    train_folds: list[int],
    val_ratio: float,
    seed: int,
    n_rays: int,
    cache_targets: bool = False,
    cache_jobs: int = 8,
) -> tuple[Subset, Subset, list[int]]:
    """Deterministically split `train_folds` into (1-val_ratio) train and val_ratio val."""
    full_train_aug = PanNukeStarDistDataset(
        train_folds,
        PROCESSED_DATA_DIR,
        n_rays=n_rays,
        augment=True,
        cache_targets=cache_targets,
        cache_jobs=cache_jobs,
    )
    shared_cache = (
        (full_train_aug._cached_probs, full_train_aug._cached_dists)
        if cache_targets
        else None
    )
    full_val_clean = PanNukeStarDistDataset(
        train_folds,
        PROCESSED_DATA_DIR,
        n_rays=n_rays,
        augment=False,
        return_instance_map=True,
        precomputed_cache=shared_cache,
    )
    n_total = len(full_train_aug)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_val = max(1, int(round(n_total * val_ratio)))
    val_idx = sorted(perm[:n_val].tolist())
    train_idx = sorted(perm[n_val:].tolist())
    return Subset(full_train_aug, train_idx), Subset(full_val_clean, val_idx), val_idx


def train_one_epoch(
    model: StarDistUNet,
    loader: DataLoader,
    criterion: StarDistLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "prob_loss": 0.0, "dist_loss": 0.0}
    n_batches = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        target_prob = batch["prob"].to(device, non_blocking=True)
        target_dist = batch["dist"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            prob_logits, dist_pred = model(images)
            loss, stats = criterion(prob_logits, dist_pred, target_prob, target_dist)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()

        for k in totals:
            totals[k] += stats[k]
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


@torch.no_grad()
def evaluate_loader(
    model: StarDistUNet,
    loader: DataLoader,
    criterion: StarDistLoss,
    device: torch.device,
    use_amp: bool,
    compute_pq: bool = False,
    prob_thresh: float = 0.5,
    nms_thresh: float = 0.35,
    max_pq_patches: int | None = None,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "prob_loss": 0.0, "dist_loss": 0.0}
    n_batches = 0
    acc = SegmentationMetricsAccumulator()
    pq_done = 0

    for batch in tqdm(loader, desc="Eval ", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        target_prob = batch["prob"].to(device, non_blocking=True)
        target_dist = batch["dist"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            prob_logits, dist_pred = model(images)
            _, stats = criterion(prob_logits, dist_pred, target_prob, target_dist)

        for k in totals:
            totals[k] += stats[k]
        n_batches += 1

        if compute_pq and (max_pq_patches is None or pq_done < max_pq_patches):
            probs_np = torch.sigmoid(prob_logits).float().squeeze(1).cpu().numpy()
            dists_np = dist_pred.float().cpu().numpy()
            gts_np = batch["instance_map"].numpy()
            for p_map, d_map, gt_map in zip(probs_np, dists_np, gts_np):
                if max_pq_patches is not None and pq_done >= max_pq_patches:
                    break
                pred_inst = stardist_to_instances(
                    p_map, d_map, prob_thresh=prob_thresh, nms_thresh=nms_thresh
                )
                acc.update(gt_map, pred_inst)
                pq_done += 1

    metrics = {k: v / max(n_batches, 1) for k, v in totals.items()}
    if compute_pq and pq_done > 0:
        metrics.update(acc.compute())
    return metrics


def _colorize_instances(instance_map: np.ndarray, seed: int = 42) -> np.ndarray:
    n_inst = int(instance_map.max())
    rgb = np.zeros((*instance_map.shape, 3), dtype=np.float32)
    if n_inst == 0:
        return rgb
    rng = np.random.default_rng(seed)
    colors = rng.uniform(0.25, 1.0, size=(n_inst + 1, 3))
    colors[0] = (0.0, 0.0, 0.0)
    return colors[instance_map]


def save_training_curves(history: list[dict], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [h["train"]["loss"] for h in history], label="Train total")
    axes[0].plot(epochs, [h["val"]["loss"] for h in history], label="Val total")
    axes[0].set_title("StarDist Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    pq_epochs = [h["epoch"] for h in history if "pq" in h["val"]]
    if pq_epochs:
        axes[1].plot(pq_epochs, [h["val"]["dice"] for h in history if "pq" in h["val"]], marker="o", label="Val Dice")
        axes[1].plot(pq_epochs, [h["val"]["f1_05"] for h in history if "pq" in h["val"]], marker="s", label="Val F1@0.5")
        axes[1].plot(pq_epochs, [h["val"]["pq"] for h in history if "pq" in h["val"]], marker="^", label="Val PQ")
        axes[1].set_ylim(0.0, 1.0)
        axes[1].legend()
    axes[1].set_title("Validation Instance Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_qualitative_predictions(
    model: StarDistUNet,
    dataset,
    device: torch.device,
    use_amp: bool,
    out_path: Path,
    prob_thresh: float = 0.5,
    nms_thresh: float = 0.35,
    n_examples: int = 4,
) -> None:
    model.eval()
    # Pick non-empty patches spread across the dataset
    chosen = []
    step = max(1, len(dataset) // (n_examples * 4))
    for i in range(0, len(dataset), step):
        sample = dataset[i]
        if sample["instance_map"].max().item() >= 5:
            chosen.append((i, sample))
        if len(chosen) >= n_examples:
            break
    if not chosen:
        chosen = [(i, dataset[i]) for i in range(min(n_examples, len(dataset)))]

    fig, axes = plt.subplots(len(chosen), 4, figsize=(15, 3.6 * len(chosen)))
    if len(chosen) == 1:
        axes = axes[None, :]

    for row_idx, (sample_idx, sample) in enumerate(chosen):
        img_t = sample["image"].unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            prob_logits, dist_pred = model(img_t)
        prob_np = torch.sigmoid(prob_logits).float().squeeze().cpu().numpy()
        dist_np = dist_pred.float().squeeze(0).cpu().numpy()
        gt_inst = sample["instance_map"].numpy()
        pred_inst = stardist_to_instances(prob_np, dist_np, prob_thresh=prob_thresh, nms_thresh=nms_thresh)

        acc = SegmentationMetricsAccumulator()
        acc.update(gt_inst, pred_inst)
        m = acc.compute()

        img_rgb = sample["image"].numpy().transpose(1, 2, 0)
        axes[row_idx, 0].imshow(img_rgb)
        axes[row_idx, 0].set_title(f"Test #{sample_idx} H&E")

        axes[row_idx, 1].imshow(_colorize_instances(gt_inst))
        axes[row_idx, 1].set_title(f"GT ({int(gt_inst.max())} nuclei)")

        axes[row_idx, 2].imshow(prob_np, cmap="magma", vmin=0, vmax=1)
        axes[row_idx, 2].set_title("Predicted prob")

        axes[row_idx, 3].imshow(_colorize_instances(pred_inst))
        axes[row_idx, 3].set_title(f"Pred ({int(pred_inst.max())}) | PQ={m['pq']:.2f}")

        for col in range(4):
            axes[row_idx, col].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train StarDist U-Net on PanNuke")
    parser.add_argument("--train-folds", type=int, nargs="+", default=list(DEFAULT_TRAIN_FOLDS))
    parser.add_argument("--val-folds", type=int, nargs="+", default=list(DEFAULT_VAL_FOLDS))
    parser.add_argument("--test-folds", type=int, nargs="+", default=list(DEFAULT_TEST_FOLDS))
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.0,
        help="If > 0 (e.g. 0.10 with --train-folds 1 2), carve an internal val split from train-folds instead of using --val-folds",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to an existing StarDist checkpoint to initialize weights from (continued training / warm restart)",
    )
    parser.add_argument(
        "--cache-targets",
        action="store_true",
        help="Precompute (prob, dist) in float16 RAM once (~22 GB for Fold 1+2) for 10x faster epochs on High-RAM / Colab Pro",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dist-weight", type=float, default=0.2)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--n-rays", type=int, default=N_RAYS)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--eval-pq-every", type=int, default=5)
    parser.add_argument("--val-pq-patches", type=int, default=250)
    parser.add_argument("--prob-thresh", type=float, default=0.5)
    parser.add_argument("--nms-thresh", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "segmentation")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "stardist_best.pt")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    if args.val_ratio > 0.0:
        train_base, val_base, val_idx = build_internal_val_split(
            args.train_folds,
            args.val_ratio,
            args.seed,
            args.n_rays,
            cache_targets=args.cache_targets,
            cache_jobs=max(args.num_workers, 4),
        )
        train_ds = make_subset(train_base, args.max_train_samples)
        val_ds = make_subset(val_base, args.max_val_samples)
        with open(args.out_dir / "val_split_indices.json", "w", encoding="utf-8") as f:
            json.dump({"train_folds": args.train_folds, "val_ratio": args.val_ratio, "seed": args.seed, "val_indices": val_idx}, f)
        split_desc = f"Train={args.train_folds} (1-{args.val_ratio:.2f}) InternalVal={args.val_ratio:.2f} Test={args.test_folds}"
    else:
        train_ds = make_subset(
            PanNukeStarDistDataset(
                args.train_folds,
                PROCESSED_DATA_DIR,
                n_rays=args.n_rays,
                augment=True,
                cache_targets=args.cache_targets,
                cache_jobs=max(args.num_workers, 4),
            ),
            args.max_train_samples,
        )
        val_ds = make_subset(
            PanNukeStarDistDataset(
                args.val_folds,
                PROCESSED_DATA_DIR,
                n_rays=args.n_rays,
                augment=False,
                return_instance_map=True,
                cache_targets=args.cache_targets,
                cache_jobs=max(args.num_workers, 4),
            ),
            args.max_val_samples,
        )
        split_desc = f"Train={args.train_folds} Val={args.val_folds} Test={args.test_folds}"

    print(f"Device: {device} (AMP={use_amp}) | {split_desc}")
    test_ds = make_subset(
        PanNukeStarDistDataset(
            args.test_folds, PROCESSED_DATA_DIR, n_rays=args.n_rays, augment=False, return_instance_map=True
        ),
        args.max_test_samples,
    )

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (args.num_workers > 0),
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    model = StarDistUNet(n_rays=args.n_rays, base_channels=args.base_channels).to(device)
    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        prev_ep = resume_ckpt.get("epoch", "?")
        print(f"Resumed model weights from {args.resume} (previous epoch {prev_ep}) -> fine-tuning for {args.epochs} epochs at lr={args.lr:.1e}")

    criterion = StarDistLoss(dist_weight=args.dist_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"StarDistUNet parameters: {n_params / 1e6:.2f}M | Train={len(train_ds)} Val={len(val_ds)} Test={len(test_ds)}")

    best_val_loss = float("inf")
    history: list[dict] = []
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, use_amp)
        do_pq = (epoch % args.eval_pq_every == 0) or (epoch == args.epochs)
        val_metrics = evaluate_loader(
            model,
            val_loader,
            criterion,
            device,
            use_amp,
            compute_pq=do_pq,
            prob_thresh=args.prob_thresh,
            nms_thresh=args.nms_thresh,
            max_pq_patches=args.val_pq_patches,
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        entry = {"epoch": epoch, "lr": lr_now, "time_s": round(elapsed, 2), "train": train_metrics, "val": val_metrics}
        history.append(entry)

        msg = (
            f"Epoch {epoch:02d}/{args.epochs} ({elapsed:4.1f}s) | lr={lr_now:.1e} | "
            f"train_loss={train_metrics['loss']:.4f} (p={train_metrics['prob_loss']:.3f}, d={train_metrics['dist_loss']:.2f}) | "
            f"val_loss={val_metrics['loss']:.4f}"
        )
        if "pq" in val_metrics:
            msg += f" | val_Dice={val_metrics['dice']:.3f} F1@0.5={val_metrics['f1_05']:.3f} PQ={val_metrics['pq']:.3f}"

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "n_rays": args.n_rays,
                        "base_channels": args.base_channels,
                        "prob_thresh": args.prob_thresh,
                        "nms_thresh": args.nms_thresh,
                    },
                    "val_metrics": val_metrics,
                },
                args.checkpoint,
            )
            msg += "  [best]"
        print(msg, flush=True)

    total_time = time.perf_counter() - start_time
    print(f"\nTraining finished in {total_time / 60:.1f} min. Best val_loss={best_val_loss:.4f}")

    # Load best checkpoint and evaluate on full test fold
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Evaluating best checkpoint (epoch {ckpt['epoch']}) on test fold(s) {args.test_folds}...")

    test_metrics = evaluate_loader(
        model,
        test_loader,
        criterion,
        device,
        use_amp,
        compute_pq=True,
        prob_thresh=args.prob_thresh,
        nms_thresh=args.nms_thresh,
        max_pq_patches=None,
    )
    print(
        f"TEST RESULTS -> Dice={test_metrics['dice']:.4f} | "
        f"Precision={test_metrics['precision']:.4f} | Recall={test_metrics['recall']:.4f} | "
        f"F1@0.5={test_metrics['f1_05']:.4f} | DQ={test_metrics['dq']:.4f} | "
        f"SQ={test_metrics['sq']:.4f} | PQ={test_metrics['pq']:.4f}"
    )

    with open(args.out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(args.out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_epoch": ckpt["epoch"], "test_metrics": test_metrics}, f, indent=2)

    save_training_curves(history, args.out_dir / "training_curves.png")
    save_qualitative_predictions(
        model,
        test_ds,
        device,
        use_amp,
        args.out_dir / "qualitative_predictions.png",
        prob_thresh=args.prob_thresh,
        nms_thresh=args.nms_thresh,
    )
    print(f"Saved curves, predictions, and metrics to {args.out_dir}")


if __name__ == "__main__":
    main()
