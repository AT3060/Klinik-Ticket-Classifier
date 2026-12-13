"""Evaluation metrics with uncertainty, per-class detail and abstention curves."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


def bootstrap_ci(y_true, y_pred, metric, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap over tickets. Small test sets -> wide intervals; report them."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        vals.append(metric(y_true[i], y_pred[i]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(metric(y_true, y_pred)), float(lo), float(hi)


def macro_f1(y_true, y_pred, labels=None):
    return f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)


def per_class(y_true, y_pred, labels) -> list[dict]:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return [{"label": l, "precision": round(float(a), 3), "recall": round(float(b), 3),
             "f1": round(float(c), 3), "support": int(d)} for l, a, b, c, d in zip(labels, p, r, f, s)]


def confusion(y_true, y_pred, labels) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=labels)


def coverage_curve(y_true, probs: np.ndarray, labels, thresholds=None) -> list[dict]:
    """For each confidence threshold: share of tickets handled automatically (coverage)
    and accuracy on exactly those tickets. The service-desk trade-off in one table."""
    thresholds = thresholds if thresholds is not None else [0.0, .4, .5, .6, .7, .8, .9, .95]
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    pred = np.asarray(labels)[probs.argmax(axis=1)]
    rows = []
    for t in thresholds:
        m = conf >= t
        rows.append({"threshold": t, "coverage": round(float(m.mean()), 3),
                     "accuracy_on_auto": round(float((pred[m] == y_true[m]).mean()), 3) if m.any() else None,
                     "n_auto": int(m.sum())})
    return rows


def expected_calibration_error(y_true, probs: np.ndarray, labels, bins: int = 10) -> float:
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    correct = np.asarray(labels)[probs.argmax(axis=1)] == y_true
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    """Temperature scaling on the validation split (1-D grid search on NLL)."""
    best_t, best_nll = 1.0, np.inf
    for t in np.exp(np.linspace(np.log(0.25), np.log(10), 200)):
        z = logits / t
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        nll = -logp[np.arange(len(y_idx)), y_idx].mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t
