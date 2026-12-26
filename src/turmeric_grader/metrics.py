"""Classification + detection metrics (from scratch)."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int = 4) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def classification_report(y_true, y_pred, n_classes: int = 4) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, n_classes)
    per = []
    for c in range(n_classes):
        tp = cm[c, c]
        prec = tp / max(cm[:, c].sum(), 1)
        rec = tp / max(cm[c].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        per.append(dict(precision=float(prec), recall=float(rec), f1=float(f1),
                        support=int(cm[c].sum())))
    return dict(
        accuracy=float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        macro_f1=float(np.mean([p["f1"] for p in per])),
        per_class=per,
        confusion=cm.tolist(),
        n=int(len(y_true)),
    )


def detection_report(n_truth: int, n_detected: int, n_matched: int,
                     count_errors: list[int]) -> dict:
    return dict(
        recall=float(n_matched / max(n_truth, 1)),
        precision=float(n_matched / max(n_detected, 1)),
        count_mae=float(np.mean(np.abs(count_errors))) if count_errors else 0.0,
        exact_count_rate=float(np.mean([e == 0 for e in count_errors]))
        if count_errors else 0.0,
    )
