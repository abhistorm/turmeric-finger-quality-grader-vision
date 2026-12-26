"""Procedural renderer for synthetic turmeric-finger tray images.

Each tray holds elongated, tapered rhizome "fingers" laid in a loose grid.
Grade drives base colour and defect load: mould spots, shrivelling (width
wrinkles), breakage (short, blunt fingers) and soil residue. Lighting varies
per tray (brightness gradient + channel gains) so models must white-balance.

All data is synthetic and generated on the fly; no real photographs are used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRADES = ("A_export", "B_standard", "C_low", "D_reject")
IMG = 160
TRAY_BG = np.array([72.0, 82.0, 94.0])  # slate tray

# Per-grade appearance parameters (means; per-finger jitter applied on top).
_GRADE = {
    0: dict(colour=(208, 130, 38), mould=0.005, soil=0.008, shrivel=0.05,
            break_p=0.02, ring=0.16, length=(50, 66), width=(11.5, 15.5)),
    1: dict(colour=(193, 123, 48), mould=0.022, soil=0.030, shrivel=0.16,
            break_p=0.08, ring=0.13, length=(46, 63), width=(10.5, 14.8)),
    2: dict(colour=(171, 113, 57), mould=0.062, soil=0.070, shrivel=0.38,
            break_p=0.28, ring=0.09, length=(41, 58), width=(9.8, 13.8)),
    3: dict(colour=(139, 98, 65), mould=0.150, soil=0.120, shrivel=0.65,
            break_p=0.55, ring=0.05, length=(34, 54), width=(9.0, 13.0)),
}


@dataclass
class FingerTruth:
    grade: int
    centroid: tuple[float, float]  # (y, x)
    length: float
    width: float
    broken: bool
    mould_frac: float
    soil_frac: float


@dataclass
class Tray:
    image: np.ndarray  # uint8 HxWx3
    fingers: list[FingerTruth] = field(default_factory=list)
    lighting: dict = field(default_factory=dict)


def _draw_finger(img, mask_id, fid, cy, cx, angle, length, width, grade, rng):
    p = _GRADE[grade]
    broken = rng.random() < p["break_p"]
    if broken:
        length *= rng.uniform(0.55, 0.75)
    half = length / 2.0
    R = int(half + width)
    y0, y1 = max(0, int(cy - R)), min(IMG, int(cy + R + 1))
    x0, x1 = max(0, int(cx - R)), min(IMG, int(cx + R + 1))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    dy, dx = yy - cy, xx - cx
    ca, sa = np.cos(angle), np.sin(angle)
    t = dx * ca + dy * sa          # along finger, [-half, half]
    s = -dx * sa + dy * ca         # across finger
    u = t / half                   # -1..1
    # Tapered profile: plump middle, pointed tip; broken end stays blunt.
    taper = np.sqrt(np.clip(1.0 - u**2 * 0.82, 0.02, 1.0))
    if broken:
        taper = np.where(u > 0.55, np.maximum(taper, 0.72), taper)
    # Shrivelling: sinusoidal width wrinkles + longitudinal grooves.
    wrinkle = 1.0 - p["shrivel"] * 0.28 * (0.5 + 0.5 * np.sin(t * 1.15 + rng.uniform(0, 6)))
    radius = (width / 2.0) * taper * wrinkle
    inside = (np.abs(s) <= radius) & (np.abs(u) <= 1.0)
    if inside.sum() < 40:
        return None
    # Base colour with per-finger jitter and ring texture along the length.
    base = np.array(p["colour"], float) * rng.normal(1.0, 0.095, 3) * rng.normal(1.0, 0.07)
    ring = 1.0 - p["ring"] * (0.5 + 0.5 * np.sin(t * 0.85 + 1.3)) ** 2
    shade = ring * (1.0 - 0.22 * (np.abs(s) / np.maximum(radius, 1e-6)) ** 2)
    if p["shrivel"] > 0.2:  # groove shading on shrivelled fingers
        shade = shade * (1.0 - p["shrivel"] * 0.18 * np.abs(np.sin(s * 1.4)))
    patch = img[y0:y1, x0:x1]
    for c in range(3):
        patch[..., c] = np.where(inside, base[c] * shade, patch[..., c])
    # Defect spots: mould (dark green-black) and soil (dark brown).
    mould = np.zeros(inside.shape, bool)
    soil = np.zeros(inside.shape, bool)
    for target, frac, colour in (
        (mould, p["mould"], (46, 58, 40)),
        (soil, p["soil"], (74, 54, 36)),
    ):
        n_spots = rng.poisson(frac * 260 * rng.lognormal(0, 0.55))
        for _ in range(n_spots):
            sy, sx = rng.uniform(-0.85, 0.85) * half, rng.normal(0, width / 5)
            r = rng.uniform(1.2, 3.4)
            spot = ((t - sy) ** 2 + (s - sx) ** 2 <= r * r) & inside
            target |= spot
            for c in range(3):
                patch[..., c] = np.where(spot, colour[c] * rng.uniform(0.85, 1.1),
                                         patch[..., c])
    img[y0:y1, x0:x1] = patch
    sub = mask_id[y0:y1, x0:x1]
    sub[inside] = fid
    mask_id[y0:y1, x0:x1] = sub
    ys, xs = np.nonzero(mask_id == fid)
    return FingerTruth(
        grade=grade, centroid=(float(ys.mean()), float(xs.mean())),
        length=float(length), width=float(width), broken=bool(broken),
        mould_frac=float(mould.sum() / inside.sum()),
        soil_frac=float(soil.sum() / inside.sum()),
    )


def render_tray(rng: np.random.Generator, grades: list[int],
                lighting_shift: bool = False) -> Tray:
    """Render one tray with len(grades) fingers (grid 2 cols, rows as needed)."""
    img = np.tile(TRAY_BG, (IMG, IMG, 1)).astype(float)
    img += rng.normal(0, 2.5, img.shape)  # tray grain
    # Faint tray ridges.
    img[::16, :, :] *= 0.94
    mask_id = np.full((IMG, IMG), -1, int)
    n = len(grades)
    cols = 2
    rows = int(np.ceil(n / cols))
    cell_h, cell_w = IMG / rows, IMG / cols
    fingers = []
    for i, grade in enumerate(grades):
        r, c = divmod(i, cols)
        cy = (r + 0.5) * cell_h + rng.normal(0, 2.5)
        cx = (c + 0.5) * cell_w + rng.normal(0, 3.0)
        p = _GRADE[grade]
        length = rng.uniform(*p["length"])
        width = rng.uniform(*p["width"])
        angle = rng.normal(0, 0.16)
        truth = _draw_finger(img, mask_id, i, cy, cx, angle, length, width,
                             grade, rng)
        if truth is not None:
            fingers.append(truth)
    # Lighting: brightness gradient + per-channel gains (colour temperature).
    if lighting_shift:
        gains = rng.uniform([0.72, 0.88, 1.22], [0.86, 1.0, 1.42]) \
            if rng.random() < 0.5 else rng.uniform([1.18, 1.0, 0.66], [1.38, 1.12, 0.82])
        bright = rng.uniform(0.78, 1.24)
    else:
        gains = rng.uniform(0.92, 1.08, 3)
        bright = rng.uniform(0.9, 1.1)
    gx = np.linspace(rng.uniform(0.92, 1.0), rng.uniform(1.0, 1.08), IMG)
    img = img * gains * bright * gx[None, :, None]
    img += rng.normal(0, 2.0, img.shape)
    return Tray(image=np.clip(img, 0, 255).astype(np.uint8), fingers=fingers,
                lighting=dict(gains=gains.tolist(), brightness=float(bright)))


def make_split(n_trays: int, seed: int, fingers_per_tray: int = 8,
               lighting_shift: bool = False) -> list[Tray]:
    """Balanced grades: each tray gets an even mix, shuffled."""
    rng = np.random.default_rng(seed)
    trays = []
    per_grade = fingers_per_tray // 4
    for _ in range(n_trays):
        grades = [g for g in range(4) for _ in range(per_grade)]
        rng.shuffle(grades)
        trays.append(render_tray(rng, grades, lighting_shift=lighting_shift))
    return trays
