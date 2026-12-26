"""CLI: grade one freshly rendered synthetic tray and print per-finger calls."""
from __future__ import annotations

import argparse

import numpy as np

from .features import FEATURE_NAMES, extract
from .model import MLP
from .renderer import GRADES, make_split, render_tray


def build_dataset(trays):
    from .features import match_to_truth
    X, y = [], []
    for tray in trays:
        feats, cents = extract(tray.image)
        for d, t in match_to_truth(cents, tray.fingers):
            X.append(feats[d]); y.append(tray.fingers[t].grade)
    return np.stack(X), np.array(y)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train-trays", type=int, default=160)
    args = ap.parse_args(argv)
    X, y = build_dataset(make_split(args.train_trays, seed=1))
    model = MLP(X.shape[1], seed=0)
    model.fit(X, y, epochs=250)
    rng = np.random.default_rng(args.seed)
    tray = render_tray(rng, [0, 1, 2, 3, 0, 1, 2, 3])
    feats, _ = extract(tray.image)
    for i, pred in enumerate(model.predict(feats)):
        print(f"finger {i}: predicted {GRADES[pred]}")
    print(f"features per finger: {len(FEATURE_NAMES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
