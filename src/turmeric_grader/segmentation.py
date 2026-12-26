"""From-scratch segmentation: white balance, colour-distance threshold,
morphology, and run-length connected components (NumPy only)."""
from __future__ import annotations

import numpy as np

from .renderer import TRAY_BG


def white_balance(image: np.ndarray) -> np.ndarray:
    """Normalise channel gains so the tray border matches the reference tray
    colour. This removes most per-tray lighting / colour-temperature shift."""
    img = image.astype(float)
    border = np.concatenate([
        img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3),
        img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    gains = TRAY_BG / np.maximum(bg, 1e-6)
    return img * gains


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(mask)
    ys = slice(max(0, dy), mask.shape[0] + min(0, dy))
    xs = slice(max(0, dx), mask.shape[1] + min(0, dx))
    yt = slice(max(0, -dy), mask.shape[0] + min(0, -dy))
    xt = slice(max(0, -dx), mask.shape[1] + min(0, -dx))
    out[ys, xs] = mask[yt, xt]
    return out


def erode(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out &= _shift(mask, dy, dx)
    return out


def dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out |= _shift(mask, dy, dx)
    return out


def opening(mask: np.ndarray) -> np.ndarray:
    return dilate(erode(mask))


def closing(mask: np.ndarray) -> np.ndarray:
    return erode(dilate(mask))


def foreground_mask(image: np.ndarray, thresh: float = 34.0) -> np.ndarray:
    """Pixels far (in RGB) from the white-balanced tray colour."""
    wb = white_balance(image)
    dist = np.sqrt(((wb - TRAY_BG) ** 2).sum(axis=2))
    mask = dist > thresh
    return opening(closing(mask))


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Two-pass run-length labelling with union-find. Returns (labels, n)
    with background = -1 and component ids 0..n-1."""
    h, w = mask.shape
    parent: list[int] = []

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    runs_by_row: list[list[tuple[int, int, int]]] = []  # (x0, x1, label)
    prev: list[tuple[int, int, int]] = []
    for y in range(h):
        row = mask[y]
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))
        runs = []
        for x0, x1 in zip(edges[::2], edges[1::2]):
            label = len(parent)
            parent.append(label)
            for px0, px1, plabel in prev:
                if px0 <= x1 and x0 <= px1:  # overlap/touch (8-connectivity-ish)
                    union(label, plabel)
            runs.append((int(x0), int(x1), label))
        runs_by_row.append(runs)
        prev = runs
    labels = np.full((h, w), -1, int)
    remap: dict[int, int] = {}
    for y, runs in enumerate(runs_by_row):
        for x0, x1, label in runs:
            root = find(label)
            if root not in remap:
                remap[root] = len(remap)
            labels[y, x0:x1] = remap[root]
    return labels, len(remap)


def segment(image: np.ndarray, min_area: int = 90) -> tuple[np.ndarray, list[int]]:
    """Return (label image, kept component ids) after area filtering."""
    mask = foreground_mask(image)
    labels, n = connected_components(mask)
    kept = [i for i in range(n) if int((labels == i).sum()) >= min_area]
    return labels, kept
