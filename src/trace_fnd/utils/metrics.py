from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def calibrated_probabilities(logits, temperature: float) -> np.ndarray:
    values = np.asarray(logits, dtype=float)
    if not np.isfinite(temperature) or temperature <= 0 or not np.isfinite(values).all():
        raise ValueError("Expected finite logits and a positive finite temperature")
    return expit(values / temperature)


def fit_calibration(logits, labels) -> tuple[float, float]:
    y = np.asarray(labels)
    z = np.asarray(logits, dtype=float)
    if z.ndim != 1 or z.shape != y.shape or set(y) != {0, 1} or not np.isfinite(z).all():
        raise ValueError("Calibration requires finite validation logits and both binary classes")
    signed = (1.0 - 2.0 * y) * z
    fit = minimize_scalar(lambda t: np.logaddexp(0, signed / t).mean(),
                          bounds=(0.01, 100.0), method="bounded")
    if not fit.success:
        raise ValueError("Temperature calibration failed")
    temperature = float(fit.x) if fit.fun < np.logaddexp(0, signed).mean() else 1.0
    p = calibrated_probabilities(z, temperature)
    order = p.argsort()
    thresholds = np.unique(np.r_[0.0, p, 0.5, 1.0])
    counts = np.searchsorted(p[order], thresholds, side="right")
    fn = np.r_[0, y[order].cumsum()][counts]
    tn = counts - fn
    tp = y.sum() - fn
    errors = len(y) - tp - tn
    scores = tp / (2 * tp + errors) + tn / (2 * tn + errors)
    best = thresholds[scores == scores.max()]
    return temperature, float(best[np.argmin(abs(best - 0.5))])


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
    y = np.asarray(y_true)
    p = np.asarray(y_prob).astype(float)
    if y.ndim != 1 or not y.size or y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one binary label per prediction")
    if not 0 <= threshold <= 1 or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Invalid probability or threshold")
    pred = (p > threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "ece": expected_calibration_error(y, p),
    }
    if batch_sizes is not None:
        if not batch_sizes or any(type(n) is not int or n < 1 for n in batch_sizes) or sum(batch_sizes) != len(y):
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
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
    return out
