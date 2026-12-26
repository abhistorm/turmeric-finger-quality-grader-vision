"""Per-finger features from a segmented component on the white-balanced image:
colour, defect fractions, shape (PCA geometry) and ring/groove texture."""
from __future__ import annotations

import numpy as np

from .segmentation import segment, white_balance

FEATURE_NAMES = [
    "mean_r", "mean_g", "mean_b", "r_over_g", "g_over_b", "saturation",
    "brightness", "std_lum", "dark_frac", "mould_frac", "soil_frac",
    "vivid_frac", "area", "length", "width", "elongation", "solidity",
    "perimeter_ratio", "gradient_mean", "ring_contrast", "width_cv",
]


def component_features(wb: np.ndarray, comp: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(comp)
    area = len(ys)
    px = wb[comp]
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    lum = px.mean(axis=1)
    mx, mn = px.max(axis=1), px.min(axis=1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    # Defect heuristics on white-balanced colour.
    mould = (g >= r * 0.92) & (lum < 85)            # dark green-black
    soil = (r > g) & (g > b) & (lum < 78) & ~mould  # dark brown
    vivid = (r > 165) & (r > g * 1.35)              # bright orange flesh
    # PCA geometry.
    coords = np.stack([ys - ys.mean(), xs - xs.mean()], axis=1).astype(float)
    cov = coords.T @ coords / max(area, 1)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-9)
    length = 4.0 * np.sqrt(evals[1])   # ~full extent of major axis
    width = 4.0 * np.sqrt(evals[0])
    proj = coords @ evecs[:, 1]
    # Width profile along the finger -> shrivelling raises its variation.
    bins = np.clip(((proj - proj.min()) / max(proj.ptp(), 1e-6) * 12).astype(int), 0, 11)
    counts = np.bincount(bins, minlength=12).astype(float)
    core = counts[2:10]
    width_cv = core.std() / max(core.mean(), 1e-6)
    solidity = area / max(length * width, 1e-6)
    # Perimeter via boundary pixels.
    eroded = comp.copy()
    eroded[1:, :] &= comp[:-1, :]; eroded[:-1, :] &= comp[1:, :]
    eroded[:, 1:] &= comp[:, :-1]; eroded[:, :-1] &= comp[:, 1:]
    perimeter = int((comp & ~eroded).sum())
    # Texture: gradient magnitude inside the component (rings + grooves).
    grey = wb.mean(axis=2)
    gy, gx = np.gradient(grey)
    grad = np.sqrt(gy**2 + gx**2)[comp]
    return np.array([
        r.mean() / 255, g.mean() / 255, b.mean() / 255,
        r.mean() / max(g.mean(), 1e-6), g.mean() / max(b.mean(), 1e-6),
        sat.mean(), lum.mean() / 255, lum.std() / 255,
        float((lum < 80).mean()), float(mould.mean()), float(soil.mean()),
        float(vivid.mean()), area / 1000.0, length / 100.0, width / 20.0,
        length / max(width, 1e-6), solidity,
        perimeter / max(2 * (length + width), 1e-6),
        grad.mean() / 50.0, float(np.percentile(grad, 90)) / 50.0, width_cv,
    ], float)


def extract(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (features [n, d], centroids [n, 2]) for detected fingers."""
    wb = white_balance(image)
    labels, kept = segment(image)
    feats, cents = [], []
    for cid in kept:
        comp = labels == cid
        feats.append(component_features(wb, comp))
        ys, xs = np.nonzero(comp)
        cents.append([ys.mean(), xs.mean()])
    if not feats:
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros((0, 2))
    return np.stack(feats), np.stack(cents)


def match_to_truth(centroids: np.ndarray, truth, max_dist: float = 22.0):
    """Greedy nearest-centroid matching. Returns (det_idx, truth_idx) pairs."""
    pairs, used = [], set()
    if len(centroids) == 0 or not truth:
        return pairs
    tcent = np.array([f.centroid for f in truth])
    dists = np.sqrt(((centroids[:, None, :] - tcent[None]) ** 2).sum(axis=2))
    order = np.argsort(dists, axis=None)
    used_d = set()
    for flat in order:
        d, t = divmod(int(flat), len(truth))
        if dists[d, t] > max_dist:
            break
        if d in used_d or t in used:
            continue
        used_d.add(d); used.add(t)
        pairs.append((d, t))
    return pairs
