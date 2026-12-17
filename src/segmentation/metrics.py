"""Instance segmentation metrics: Binary Dice, Detection F1@0.5, and Panoptic Quality (PQ)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _relabel_consecutive(label_map: np.ndarray) -> tuple[np.ndarray, int]:
    """Remap positive instance IDs to consecutive integers 1..K."""
    unique_ids = np.unique(label_map)
    unique_ids = unique_ids[unique_ids > 0]
    k = int(unique_ids.size)
    if k == 0:
        return np.zeros_like(label_map, dtype=np.int32), 0
    out = np.zeros(label_map.shape, dtype=np.int32)
    for new_id, old_id in enumerate(unique_ids, start=1):
        out[label_map == old_id] = new_id
    return out, k


def match_instances_iou(
    gt_map: np.ndarray,
    pred_map: np.ndarray,
    iou_thresh: float = 0.5,
) -> tuple[int, int, int, float]:
    """Compute exact 1-to-1 instance matches at IoU > iou_thresh (guaranteed unique for >= 0.5).

    Returns:
        (tp, fp, fn, sum_iou_tp)
    """
    gt, n_gt = _relabel_consecutive(gt_map)
    pred, n_pred = _relabel_consecutive(pred_map)

    if n_gt == 0 and n_pred == 0:
        return 0, 0, 0, 0.0
    if n_gt == 0:
        return 0, n_pred, 0, 0.0
    if n_pred == 0:
        return 0, 0, n_gt, 0.0

    # Fast contingency matrix via flat bincount
    stride = n_pred + 1
    pair_ids = gt.ravel() * stride + pred.ravel()
    counts = np.bincount(pair_ids, minlength=(n_gt + 1) * stride).reshape(n_gt + 1, stride)

    inter = counts[1:, 1:].astype(np.float64)
    gt_areas = counts[1:, :].sum(axis=1, keepdims=True).astype(np.float64)
    pred_areas = counts[:, 1:].sum(axis=0, keepdims=True).astype(np.float64)
    union = gt_areas + pred_areas - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    matches = iou > iou_thresh
    tp = int(matches.sum())
    fp = n_pred - tp
    fn = n_gt - tp
    sum_iou = float(iou[matches].sum())
    return tp, fp, fn, sum_iou


@dataclass
class SegmentationMetricsAccumulator:
    """Accumulates global pixel Dice and dataset-level DQ / SQ / PQ across patches."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    sum_iou: float = 0.0
    fg_inter: int = 0
    fg_gt: int = 0
    fg_pred: int = 0

    def update(self, gt_map: np.ndarray, pred_map: np.ndarray, iou_thresh: float = 0.5) -> None:
        tp, fp, fn, s_iou = match_instances_iou(gt_map, pred_map, iou_thresh=iou_thresh)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.sum_iou += s_iou

        gt_fg = gt_map > 0
        pred_fg = pred_map > 0
        self.fg_inter += int(np.logical_and(gt_fg, pred_fg).sum())
        self.fg_gt += int(gt_fg.sum())
        self.fg_pred += int(pred_fg.sum())

    def compute(self) -> dict[str, float]:
        denom_dice = self.fg_gt + self.fg_pred
        dice = (2.0 * self.fg_inter / denom_dice) if denom_dice > 0 else 1.0

        prec = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0
        rec = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        denom_dq = self.tp + 0.5 * self.fp + 0.5 * self.fn
        dq = (self.tp / denom_dq) if denom_dq > 0 else 1.0
        sq = (self.sum_iou / self.tp) if self.tp > 0 else 0.0
        pq = dq * sq

        return {
            "dice": dice,
            "precision": prec,
            "recall": rec,
            "f1_05": f1,
            "dq": dq,
            "sq": sq,
            "pq": pq,
            "tp": float(self.tp),
            "fp": float(self.fp),
            "fn": float(self.fn),
        }
