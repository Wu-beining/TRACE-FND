from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1 else y_prob <= hi)
        if not np.any(mask):
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (mask.mean()) * abs(acc - conf)
    return float(ece)


def classification_metrics(
    y_true: list[int],
    y_prob: list[float],
    threshold: float = 0.5,
    *,
    batch_sizes: list[int] | None = None,
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob).astype(float)
    pred = (p >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "ece": expected_calibration_error(y, p),
    }
    if batch_sizes is not None:
        if not batch_sizes or min(batch_sizes) < 1 or sum(batch_sizes) != len(y):
            raise ValueError("Batch sizes must be positive and cover all predictions")
        accuracies, macro_f1s = [], []
        start = 0
        for size in batch_sizes:
            end = start + size
            actual, predicted = y[start:end], pred[start:end]
            accuracies.append(accuracy_score(actual, predicted))
            macro_f1s.append(f1_score(actual, predicted, average="macro", zero_division=0))
            start = end
        out["batch_mean_accuracy"] = float(np.mean(accuracies))
        out["batch_mean_macro_f1"] = float(np.mean(macro_f1s))
    try:
        out["auroc"] = float(roc_auc_score(y, p))
    except Exception:
        out["auroc"] = float("nan")
    return out
