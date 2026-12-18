"""Pathomics feature extraction for individual nuclei in H&E histopathology patches.

Extracts 51 interpretable computational-pathology features per nucleus across 5 families:
  1. Morphology (13)       : area, perimeter, axes, aspect ratio, eccentricity, solidity, circularity, Hu moments
  2. Color & H&E Stain (18): RGB stats + Ruifrok-Johnston Hematoxylin/Eosin optical density stats
  3. Perinuclear Ring (6)  : immediate 4-px cytoplasmic/stromal ring RGB, H/E, and nuclear-cytoplasmic H contrast
  4. Chromatin Texture (8) : rotation-invariant GLCM (6) + intensity entropy + Sobel gradient magnitude
  5. Spatial Context (6)   : nearest-neighbor distances, local crowding (30/60 px), and local neighbor mean area

All features depend ONLY on `(image, instance_map)` — zero ground-truth class leakage — so the exact
same extractor runs seamlessly on GT masks (Oracle) and StarDist-predicted masks (End-to-End).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, sobel
from scipy.spatial.distance import cdist
from skimage.color import rgb2hed
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import moments_hu, regionprops

FEATURE_NAMES: list[str] = [
    # 1. Morphology (13)
    "morph_area",
    "morph_perimeter",
    "morph_equiv_diameter",
    "morph_major_axis",
    "morph_minor_axis",
    "morph_aspect_ratio",
    "morph_eccentricity",
    "morph_solidity",
    "morph_extent",
    "morph_circularity",
    "morph_convex_area",
    "morph_hu0_log",
    "morph_hu1_log",
    # 2. Color & H&E Stain (18)
    "rgb_r_mean",
    "rgb_r_std",
    "rgb_g_mean",
    "rgb_g_std",
    "rgb_b_mean",
    "rgb_b_std",
    "rgb_r_q25",
    "rgb_r_q75",
    "rgb_b_q25",
    "rgb_b_q75",
    "hed_h_mean",
    "hed_h_std",
    "hed_h_p10",
    "hed_h_p50",
    "hed_h_p90",
    "hed_h_skew",
    "hed_e_mean",
    "hed_e_std",
    # 3. Perinuclear Ring (6)
    "ring_r_mean",
    "ring_g_mean",
    "ring_b_mean",
    "ring_h_mean",
    "ring_e_mean",
    "ring_h_contrast",
    # 4. Chromatin Texture (8)
    "tex_glcm_contrast",
    "tex_glcm_dissimilarity",
    "tex_glcm_homogeneity",
    "tex_glcm_energy",
    "tex_glcm_correlation",
    "tex_glcm_asm",
    "tex_entropy",
    "tex_grad_mean",
    # 5. Spatial Architecture (6)
    "spatial_nn1_dist",
    "spatial_nn3_dist",
    "spatial_count_30px",
    "spatial_count_60px",
    "spatial_neighbor_area_mean",
    "spatial_area_ratio_local",
]

_RING_STRUCT = np.ones((9, 9), dtype=bool)  # ~4-px dilation radius
_GLCM_LEVELS = 16
_GLCM_ANGLES = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]


def _signed_log(x: float) -> float:
    return float(np.sign(x) * np.log1p(abs(x)))


def _safe_skew(vals: np.ndarray) -> float:
    if vals.size < 3:
        return 0.0
    mu = float(vals.mean())
    std = float(vals.std())
    if std < 1e-6:
        return 0.0
    centered = (vals - mu) / std
    return float(np.mean(centered ** 3))


def extract_patch_features(
    image_rgb: np.ndarray,
    instance_map: np.ndarray,
    class_map: np.ndarray | None = None,
    min_area: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract Pathomics feature matrix `(K, F)` for all nuclei in a single patch.

    Args:
        image_rgb: (H, W, 3) uint8 RGB H&E image.
        instance_map: (H, W) integer mask (0 = background, 1..M = instance IDs).
        class_map: Optional (H, W) uint8 mask (0 = background, 1..5 = PanNuke class + 1).
        min_area: Skip degenerate instances smaller than this pixel count.

    Returns:
        features: (K, len(FEATURE_NAMES)) float32 feature array.
        instance_ids: (K,) int32 original instance IDs from `instance_map`.
        labels: (K,) int32 majority class ID in `1..5` (or None if `class_map` is None).
    """
    n_feat = len(FEATURE_NAMES)
    if instance_map.max() == 0:
        empty_f = np.empty((0, n_feat), dtype=np.float32)
        empty_id = np.empty((0,), dtype=np.int32)
        empty_lbl = np.empty((0,), dtype=np.int32) if class_map is not None else None
        return empty_f, empty_id, empty_lbl

    h, w = image_rgb.shape[:2]
    img_f = image_rgb.astype(np.float32) / 255.0
    hed = rgb2hed(img_f).astype(np.float32)  # (H, W, 3): H, E, D
    h_chan = hed[:, :, 0]
    e_chan = hed[:, :, 1]

    # Grayscale & Sobel gradient magnitude once per patch
    gray = (0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]).astype(np.float32)
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    grad_mag = np.hypot(gx, gy)
    gray_q = np.clip((gray * (_GLCM_LEVELS - 1)).astype(np.uint8), 0, _GLCM_LEVELS - 1)

    props = regionprops(instance_map)
    valid_props = [p for p in props if p.area >= min_area]
    k = len(valid_props)
    if k == 0:
        empty_f = np.empty((0, n_feat), dtype=np.float32)
        empty_id = np.empty((0,), dtype=np.int32)
        empty_lbl = np.empty((0,), dtype=np.int32) if class_map is not None else None
        return empty_f, empty_id, empty_lbl

    # Precompute spatial neighborhood statistics from centroids & areas
    centroids = np.array([p.centroid for p in valid_props], dtype=np.float32)  # (K, 2)
    areas_all = np.array([float(p.area) for p in valid_props], dtype=np.float32)

    if k > 1:
        dmat = cdist(centroids, centroids, metric="euclidean")
        np.fill_diagonal(dmat, np.inf)
        sorted_d = np.sort(dmat, axis=1)
        nn1_all = sorted_d[:, 0]
        nn3_all = sorted_d[:, : min(3, k - 1)].mean(axis=1)
        cnt30_all = (dmat <= 30.0).sum(axis=1).astype(np.float32)
        cnt60_all = (dmat <= 60.0).sum(axis=1).astype(np.float32)
        neigh_area_all = np.empty(k, dtype=np.float32)
        for i in range(k):
            nb_mask = dmat[i] <= 60.0
            neigh_area_all[i] = float(areas_all[nb_mask].mean()) if nb_mask.any() else areas_all[i]
    else:
        nn1_all = np.full(k, 256.0, dtype=np.float32)
        nn3_all = np.full(k, 256.0, dtype=np.float32)
        cnt30_all = np.zeros(k, dtype=np.float32)
        cnt60_all = np.zeros(k, dtype=np.float32)
        neigh_area_all = areas_all.copy()

    features = np.zeros((k, n_feat), dtype=np.float32)
    instance_ids = np.zeros((k,), dtype=np.int32)
    labels = np.zeros((k,), dtype=np.int32) if class_map is not None else None

    for idx, prop in enumerate(valid_props):
        inst_id = int(prop.label)
        instance_ids[idx] = inst_id

        r0, c0, r1, c1 = prop.bbox
        mask = prop.image  # bool crop inside [r0:r1, c0:c1]

        # Majority class label inside this nucleus (if GT class_map provided)
        if labels is not None and class_map is not None:
            cls_vals = class_map[r0:r1, c0:c1][mask]
            nz_cls = cls_vals[cls_vals > 0]
            if nz_cls.size > 0:
                labels[idx] = int(np.bincount(nz_cls).argmax())
            else:
                labels[idx] = 0

        # 1. Morphology
        area = float(prop.area)
        perim = float(prop.perimeter)
        equiv_d = float(prop.equivalent_diameter_area)
        maj = float(prop.axis_major_length)
        min_ax = float(prop.axis_minor_length)
        aspect = maj / (min_ax + 1e-6)
        ecc = float(prop.eccentricity)
        solidity = float(prop.solidity)
        extent = float(prop.extent)
        circ = float(4.0 * np.pi * area / (perim * perim + 1e-6))
        conv_area = float(prop.area_convex)
        hu = moments_hu(prop.moments_normalized)
        hu0 = _signed_log(float(hu[0]))
        hu1 = _signed_log(float(hu[1]))

        # 2. Color & H&E Stain inside nucleus
        rgb_pix = img_f[r0:r1, c0:c1][mask]  # (N_px, 3)
        r_vals = rgb_pix[:, 0]
        g_vals = rgb_pix[:, 1]
        b_vals = rgb_pix[:, 2]

        h_vals = h_chan[r0:r1, c0:c1][mask]
        e_vals = e_chan[r0:r1, c0:c1][mask]
        h_mean = float(h_vals.mean())
        h_p10, h_p50, h_p90 = np.percentile(h_vals, [10, 50, 90])

        # 3. Perinuclear Ring (~4-px dilated halo minus nucleus)
        pad = 4
        pr0, pr1 = max(0, r0 - pad), min(h, r1 + pad)
        pc0, pc1 = max(0, c0 - pad), min(w, c1 + pad)
        nuc_pad = instance_map[pr0:pr1, pc0:pc1] == inst_id
        dilated = binary_dilation(nuc_pad, structure=_RING_STRUCT)
        # Prefer pure background/cytoplasm pixels in the ring; fall back to any non-self pixel
        ring_bg = dilated & (instance_map[pr0:pr1, pc0:pc1] == 0)
        ring_mask = ring_bg if ring_bg.any() else (dilated & (~nuc_pad))
        if ring_mask.any():
            ring_rgb = img_f[pr0:pr1, pc0:pc1][ring_mask]
            ring_r = float(ring_rgb[:, 0].mean())
            ring_g = float(ring_rgb[:, 1].mean())
            ring_b = float(ring_rgb[:, 2].mean())
            ring_h = float(h_chan[pr0:pr1, pc0:pc1][ring_mask].mean())
            ring_e = float(e_chan[pr0:pr1, pc0:pc1][ring_mask].mean())
        else:
            ring_r, ring_g, ring_b = float(r_vals.mean()), float(g_vals.mean()), float(b_vals.mean())
            ring_h, ring_e = h_mean, float(e_vals.mean())
        ring_h_contrast = h_mean - ring_h

        # 4. Chromatin Texture (GLCM on bbox + masked entropy & gradient)
        q_crop = gray_q[r0:r1, c0:c1]
        if q_crop.shape[0] >= 2 and q_crop.shape[1] >= 2:
            glcm = graycomatrix(
                q_crop,
                distances=[1],
                angles=_GLCM_ANGLES,
                levels=_GLCM_LEVELS,
                symmetric=True,
                normed=True,
            )
            glcm_contrast = float(graycoprops(glcm, "contrast").mean())
            glcm_dissim = float(graycoprops(glcm, "dissimilarity").mean())
            glcm_homog = float(graycoprops(glcm, "homogeneity").mean())
            glcm_energy = float(graycoprops(glcm, "energy").mean())
            glcm_corr = float(graycoprops(glcm, "correlation").mean())
            glcm_asm = float(graycoprops(glcm, "ASM").mean())
        else:
            glcm_contrast = glcm_dissim = glcm_corr = 0.0
            glcm_homog = glcm_energy = glcm_asm = 1.0

        q_pix = q_crop[mask]
        hist = np.bincount(q_pix, minlength=_GLCM_LEVELS).astype(np.float64)
        hist /= hist.sum() + 1e-12
        nz_p = hist[hist > 0]
        entropy = float(-(nz_p * np.log2(nz_p)).sum())
        grad_mean = float(grad_mag[r0:r1, c0:c1][mask].mean())

        # 5. Spatial Architecture
        nn1 = float(nn1_all[idx])
        nn3 = float(nn3_all[idx])
        c30 = float(cnt30_all[idx])
        c60 = float(cnt60_all[idx])
        n_area = float(neigh_area_all[idx])
        area_ratio = area / (n_area + 1e-6)

        features[idx] = [
            # Morpho (13)
            area, perim, equiv_d, maj, min_ax, aspect, ecc, solidity, extent, circ, conv_area, hu0, hu1,
            # Color & H&E (18)
            float(r_vals.mean()), float(r_vals.std()),
            float(g_vals.mean()), float(g_vals.std()),
            float(b_vals.mean()), float(b_vals.std()),
            float(np.percentile(r_vals, 25)), float(np.percentile(r_vals, 75)),
            float(np.percentile(b_vals, 25)), float(np.percentile(b_vals, 75)),
            h_mean, float(h_vals.std()), float(h_p10), float(h_p50), float(h_p90), _safe_skew(h_vals),
            float(e_vals.mean()), float(e_vals.std()),
            # Perinuclear ring (6)
            ring_r, ring_g, ring_b, ring_h, ring_e, ring_h_contrast,
            # Texture (8)
            glcm_contrast, glcm_dissim, glcm_homog, glcm_energy, glcm_corr, glcm_asm, entropy, grad_mean,
            # Spatial (6)
            nn1, nn3, c30, c60, n_area, area_ratio,
        ]

    # Guard against any NaN/Inf from degenerate edge nuclei
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features, instance_ids, labels
