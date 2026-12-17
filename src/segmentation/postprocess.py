"""StarDist NMS post-processing: convert (prob, dist) maps into a 2D instance_map."""

from __future__ import annotations

import numpy as np
from skimage.draw import polygon
from skimage.feature import peak_local_max

from src.data.stardist_targets import get_ray_angles


def stardist_to_instances(
    prob: np.ndarray,
    dist: np.ndarray,
    prob_thresh: float = 0.5,
    nms_thresh: float = 0.35,
    min_distance: int = 2,
    min_area: int = 6,
) -> np.ndarray:
    """Reconstruct a 2D instance segmentation mask from StarDist `(prob, dist)` predictions.

    Args:
        prob: (H, W) float array in [0, 1] (after sigmoid).
        dist: (n_rays, H, W) float array of non-negative radial distances in pixels.
        prob_thresh: Minimum center probability to propose a candidate nucleus polygon.
        nms_thresh: Maximum allowed pixel IoU with an already accepted higher-score nucleus.
        min_distance: Minimum spatial separation (in pixels) for initial peak detection.
        min_area: Minimum rasterized polygon area (in pixels) to keep.

    Returns:
        instance_map: (H, W) int32 array where 0 = background and 1..K = instance IDs.
    """
    prob = np.asarray(prob, dtype=np.float32)
    dist = np.asarray(dist, dtype=np.float32)
    h, w = prob.shape
    n_rays = dist.shape[0]
    label_map = np.zeros((h, w), dtype=np.int32)

    coords = peak_local_max(
        prob,
        min_distance=min_distance,
        threshold_abs=prob_thresh,
        exclude_border=False,
    )
    if coords.shape[0] == 0:
        return label_map

    # Process candidates from highest to lowest center probability
    scores = prob[coords[:, 0], coords[:, 1]]
    order = np.argsort(-scores)
    coords = coords[order]

    angles = get_ray_angles(n_rays)
    sin_a = np.sin(angles)
    cos_a = np.cos(angles)

    areas: dict[int, int] = {}
    next_id = 1

    for cy, cx in coords:
        radii = dist[:, cy, cx]
        vy = cy + radii * sin_a
        vx = cx + radii * cos_a
        rr, cc = polygon(vy, vx, shape=(h, w))
        cand_area = rr.size
        if cand_area < min_area:
            continue

        # Check pixel IoU against already accepted nuclei
        existing = label_map[rr, cc]
        nz = existing[existing > 0]
        suppress = False
        if nz.size > 0:
            overlap_ids, overlap_counts = np.unique(nz, return_counts=True)
            for oid, inter in zip(overlap_ids, overlap_counts):
                union = cand_area + areas[int(oid)] - int(inter)
                if union > 0 and (int(inter) / union) > nms_thresh:
                    suppress = True
                    break

        if suppress:
            continue

        # Paint only unclaimed pixels so higher-confidence nuclei retain ownership of overlaps
        free = existing == 0
        paint_area = int(free.sum())
        if paint_area < min_area:
            continue

        label_map[rr[free], cc[free]] = next_id
        areas[next_id] = paint_area
        next_id += 1

    return label_map
