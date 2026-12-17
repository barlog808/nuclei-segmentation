"""StarDist 2D ground-truth target computation (object probability & radial distances).

Given an `instance_map` of shape (H, W) with 0 = background and 1..K = unique nucleus IDs:
  - `prob` (H, W) float32 in [0, 1]:
      Normalized Euclidean distance transform inside each nucleus (1.0 at each nucleus center,
      decreasing smoothly toward 0 at the boundary and 0 on background).
  - `dist` (n_rays, H, W) float32 >= 0:
      For every foreground pixel, the Euclidean distance along `n_rays` equiangular rays
      until exiting the same nucleus instance.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects


def get_ray_angles(n_rays: int = 32) -> np.ndarray:
    """Return `n_rays` evenly spaced angles in [0, 2*pi)."""
    return np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False, dtype=np.float32)


def compute_object_probabilities(instance_map: np.ndarray) -> np.ndarray:
    """Compute normalized per-instance Euclidean distance transform in [0, 1]."""
    h, w = instance_map.shape
    prob = np.zeros((h, w), dtype=np.float32)
    if instance_map.max() == 0:
        return prob

    slices = find_objects(instance_map)
    for inst_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        crop = instance_map[slc] == inst_id
        # Pad by 1 pixel of False so boundary pixels adjacent to image edges get distance 1
        padded = np.pad(crop, pad_width=1, mode="constant", constant_values=False)
        edt = distance_transform_edt(padded)[1:-1, 1:-1]
        max_val = float(edt.max())
        if max_val > 0.0:
            edt = edt / max_val
        prob_crop = prob[slc]
        prob_crop[crop] = edt[crop]

    return prob


def compute_star_distances(
    instance_map: np.ndarray,
    n_rays: int = 32,
    max_dist: int = 128,
) -> np.ndarray:
    """Vectorized ray-marching to compute `n_rays` radial distances for all foreground pixels.

    Uses active-ray pruning: rays are marched outward step-by-step and dropped as soon as
    they exit their nucleus, keeping runtime to ~10-20 ms per 256x256 patch in pure NumPy.
    """
    h, w = instance_map.shape
    dist = np.zeros((n_rays, h, w), dtype=np.float32)
    fg_y, fg_x = np.nonzero(instance_map)
    n_fg = fg_y.size
    if n_fg == 0:
        return dist

    angles = get_ray_angles(n_rays)
    sin_a = np.sin(angles)
    cos_a = np.cos(angles)

    # Pad by 1 pixel of 0 so out-of-bounds naturally terminates rays
    padded = np.pad(instance_map, pad_width=1, mode="constant", constant_values=0)
    fg_labels = instance_map[fg_y, fg_x]

    # Flatten (n_fg, n_rays) into 1D arrays for fast active-set marching
    n_total = n_fg * n_rays
    y0 = np.repeat(fg_y.astype(np.float32) + 1.0, n_rays)
    x0 = np.repeat(fg_x.astype(np.float32) + 1.0, n_rays)
    dy = np.tile(sin_a, n_fg)
    dx = np.tile(cos_a, n_fg)
    labels = np.repeat(fg_labels, n_rays)

    ray_dists = np.zeros(n_total, dtype=np.float32)
    active = np.arange(n_total, dtype=np.int32)

    for step in range(1, max_dist + 1):
        if active.size == 0:
            break
        cy = np.rint(y0[active] + step * dy[active]).astype(np.int32)
        cx = np.rint(x0[active] + step * dx[active]).astype(np.int32)

        # Clip to padded bounds (border is 0, which never equals a positive label)
        np.clip(cy, 0, h + 1, out=cy)
        np.clip(cx, 0, w + 1, out=cx)

        still_inside = padded[cy, cx] == labels[active]
        active = active[still_inside]
        if active.size > 0:
            ray_dists[active] = float(step)

    # Add 0.5 px so a single-pixel boundary has non-zero radius (~0.5 px)
    ray_dists += 0.5
    dist[:, fg_y, fg_x] = ray_dists.reshape(n_fg, n_rays).T
    return dist


def compute_stardist_targets(
    instance_map: np.ndarray,
    n_rays: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute both StarDist training targets `(prob, dist)` from an `instance_map`."""
    prob = compute_object_probabilities(instance_map)
    dist = compute_star_distances(instance_map, n_rays=n_rays)
    return prob, dist
