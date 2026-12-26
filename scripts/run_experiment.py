"""Full experiment: tray-disjoint splits, MLP vs colour-rule baseline,
lighting-shift robustness slice. Writes results.json + 3 figures.
All data is SYNTHETIC (procedural renderer); metrics describe this
synthetic task only."""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from turmeric_grader import (FEATURE_NAMES, GRADES, MLP, classification_report,
                             colour_rule_baseline, detection_report, extract,
                             make_split, match_to_truth)

SHORT = ["A export", "B standard", "C low", "D reject"]


def dataset(trays):
    X, y, det = [], [], dict(truth=0, detected=0, matched=0, errors=[])
    for tray in trays:
        feats, cents = extract(tray.image)
        pairs = match_to_truth(cents, tray.fingers)
        det["truth"] += len(tray.fingers)
        det["detected"] += len(feats)
        det["matched"] += len(pairs)
        det["errors"].append(len(feats) - len(tray.fingers))
        for d, t in pairs:
            X.append(feats[d]); y.append(tray.fingers[t].grade)
    return np.stack(X), np.array(y), det


def main():
    t0 = time.time()
    train = make_split(220, seed=11)
    val = make_split(60, seed=22)
    test = make_split(60, seed=33)
    shift = make_split(60, seed=44, lighting_shift=True)
    Xtr, ytr, _ = dataset(train)
    Xva, yva, _ = dataset(val)
    Xte, yte, det_te = dataset(test)
    Xsh, ysh, det_sh = dataset(shift)
    print(f"train {Xtr.shape} val {Xva.shape} test {Xte.shape} shift {Xsh.shape}")

    model = MLP(Xtr.shape[1], hidden=64, seed=0)
    hist = model.fit(Xtr, ytr, epochs=350)
    results = {
        "synthetic": True,
        "split": "tray-disjoint (220 train / 60 val / 60 test / 60 lighting-shift trays, 8 fingers each)",
        "n_train_fingers": int(len(ytr)), "n_test_fingers": int(len(yte)),
        "n_shift_fingers": int(len(ysh)),
        "train_loss_first": hist[0], "train_loss_last": hist[-1],
        "val": classification_report(yva, model.predict(Xva)),
        "test": classification_report(yte, model.predict(Xte)),
        "lighting_shift": classification_report(ysh, model.predict(Xsh)),
        "baseline_test": classification_report(yte, colour_rule_baseline(Xte, FEATURE_NAMES)),
        "baseline_shift": classification_report(ysh, colour_rule_baseline(Xsh, FEATURE_NAMES)),
        "detection_test": detection_report(det_te["truth"], det_te["detected"],
                                           det_te["matched"], det_te["errors"]),
        "detection_shift": detection_report(det_sh["truth"], det_sh["detected"],
                                            det_sh["matched"], det_sh["errors"]),
        "runtime_s": None,
    }
    img_dir = ROOT / "docs" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: sample trays with predicted grades at detected centroids.
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    for ax, tray in zip(axes.ravel(), test[:4]):
        feats, cents = extract(tray.image)
        pred = model.predict(feats)
        ax.imshow(tray.image)
        for (cy, cx), p in zip(cents, pred):
            ax.text(cx, cy, SHORT[p][0], color="white", fontsize=13,
                    fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", fc="black", alpha=0.55, ec="none"))
        ax.set_title("synthetic tray — predicted grade per finger")
        ax.axis("off")
    fig.tight_layout(); fig.savefig(img_dir / "sample_trays.png", dpi=130); plt.close(fig)

    # Figure 2: confusion matrix (test).
    cm = np.array(results["test"]["confusion"], float)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cmn, cmap="YlOrBr", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{int(cm[i, j])}\n{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.55 else "black", fontsize=10)
    ax.set_xticks(range(4), SHORT); ax.set_yticks(range(4), SHORT)
    ax.set_xlabel("predicted"); ax.set_ylabel("true grade")
    ax.set_title(f"Test confusion matrix (accuracy {results['test']['accuracy']:.3f})")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout(); fig.savefig(img_dir / "confusion_matrix.png", dpi=130); plt.close(fig)

    # Figure 3: robustness — MLP vs baseline, normal vs lighting shift + per-grade F1.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = ["MLP\ntest", "MLP\nlighting shift", "Colour rule\ntest", "Colour rule\nlighting shift"]
    accs = [results[k]["accuracy"] for k in
            ("test", "lighting_shift", "baseline_test", "baseline_shift")]
    f1s = [results[k]["macro_f1"] for k in
           ("test", "lighting_shift", "baseline_test", "baseline_shift")]
    x = np.arange(4)
    axes[0].bar(x - 0.19, accs, 0.38, label="accuracy", color="#d98a1f")
    axes[0].bar(x + 0.19, f1s, 0.38, label="macro-F1", color="#5b7a99")
    for xi, v in zip(x, accs):
        axes[0].text(xi - 0.19, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    axes[0].set_xticks(x, labels, fontsize=9); axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Robustness to lighting shift"); axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)
    grade_f1 = [p["f1"] for p in results["test"]["per_class"]]
    axes[1].bar(SHORT, grade_f1, color=["#e8a020", "#c98a3a", "#9a7a4a", "#6b5a44"])
    for xi, v in enumerate(grade_f1):
        axes[1].text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    axes[1].set_ylim(0, 1.08); axes[1].set_title("Per-grade F1 (test, MLP)")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(img_dir / "robustness.png", dpi=130); plt.close(fig)

    results["runtime_s"] = round(time.time() - t0, 1)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in
          ("test", "lighting_shift", "baseline_test", "baseline_shift",
           "detection_test", "runtime_s")}, indent=2)[:3000])


if __name__ == "__main__":
    main()
