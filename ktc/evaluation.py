"""One evaluation routine for every model (TF-IDF baselines and the transformer), so the
numbers in the README are computed the same way for all of them.

evaluate(...) writes, per model and test set:
    <name>.json        macro-F1 with 95 % bootstrap CI, accuracy, per-class P/R/F1,
                       confusion matrix, accuracy per writing style, coverage curve,
                       calibration error (ECE) and the list of errors
    <name>_cm.png      confusion matrix (counts, row-normalised colour)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import (bootstrap_ci, confusion, coverage_curve, expected_calibration_error, macro_f1,
                      per_class)
from .predictor import Policy


def evaluate(rows: list[dict], probs: np.ndarray, labels: list[str], out_dir: str | Path, name: str,
             policy: Policy | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.array([r["label"] for r in rows])
    pred = np.array(labels)[probs.argmax(axis=1)]
    f1, lo, hi = bootstrap_ci(y, pred, lambda a, b: macro_f1(a, b, labels))
    acc, alo, ahi = bootstrap_ci(y, pred, lambda a, b: float((a == b).mean()))
    cm = confusion(y, pred, labels)
    styles = sorted({r.get("style", "-") for r in rows})
    by_style = {s: {"n": int(m.sum()), "accuracy": round(float((y[m] == pred[m]).mean()), 3)}
                for s in styles for m in [np.array([r.get("style", "-") == s for r in rows])]}
    res = {
        "name": name, "n": len(rows),
        "macro_f1": round(f1, 4), "macro_f1_ci95": [round(lo, 4), round(hi, 4)],
        "accuracy": round(acc, 4), "accuracy_ci95": [round(alo, 4), round(ahi, 4)],
        "per_class": per_class(y, pred, labels),
        "confusion_matrix": {"labels": labels, "rows_gold_cols_pred": cm.tolist()},
        "by_style": by_style,
        "coverage_curve": coverage_curve(y, probs, labels),
        "ece": round(expected_calibration_error(y, probs, labels), 4),
        "errors": [{"id": r.get("id"), "text": r["text"], "gold": g, "pred": p,
                    "confidence": round(float(pr.max()), 3)}
                   for r, g, p, pr in zip(rows, y, pred, probs) if g != p],
    }
    if policy is not None:
        res["policy"] = policy.__dict__ | decision_summary(y, probs, labels, policy)
    (out_dir / f"{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    plot_confusion(cm, labels, out_dir / f"{name}_cm.png", f"{name}  (macro-F1 {f1:.3f}, n={len(rows)})")
    return res


def decide(probs: np.ndarray, policy: Policy) -> np.ndarray:
    """True where the policy would route automatically."""
    s = np.sort(probs, axis=1)
    top, second = s[:, -1], s[:, -2]
    return (top >= policy.min_confidence) & ((top - second) >= policy.min_margin)


def decision_summary(y, probs, labels, policy: Policy) -> dict:
    auto = decide(probs, policy)
    pred = np.array(labels)[probs.argmax(axis=1)]
    y = np.asarray(y)
    return {"auto_rate": round(float(auto.mean()), 3),
            "accuracy_on_auto": round(float((pred[auto] == y[auto]).mean()), 3) if auto.any() else None,
            "errors_auto_routed": int(((pred != y) & auto).sum()),
            "errors_sent_to_review": int(((pred != y) & ~auto).sum())}


def reliability(oos_probs: np.ndarray, amb_rows: list[dict], amb_probs: np.ndarray, labels: list[str],
                policy: Policy) -> dict:
    """Out-of-scope: share wrongly auto-routed. Ambiguous: share that is either an
    acceptable category or sent to review (both are fine), and how many went where."""
    oos_auto = decide(oos_probs, policy)
    amb_auto = decide(amb_probs, policy)
    amb_pred = np.array(labels)[amb_probs.argmax(axis=1)]
    acceptable = np.array([p in r["acceptable"] for r, p in zip(amb_rows, amb_pred)])
    return {
        "out_of_scope": {"n": len(oos_probs), "sent_to_review": round(float((~oos_auto).mean()), 3),
                         "auto_routed": int(oos_auto.sum()),
                         "mean_confidence": round(float(oos_probs.max(axis=1).mean()), 3)},
        "ambiguous": {"n": len(amb_rows), "acceptable_or_review": round(float((acceptable | ~amb_auto).mean()), 3),
                      "auto_and_acceptable": int((acceptable & amb_auto).sum()),
                      "review": int((~amb_auto).sum()),
                      "auto_and_wrong": int((~acceptable & amb_auto).sum())},
    }


def choose_policy(y_val, probs_val: np.ndarray, labels, target_accuracy: float = 0.97,
                  margins=(0.0, 0.1, 0.2, 0.3), review_budget: float = 0.0) -> Policy:
    """Largest auto-routing share on VALIDATION whose accuracy on auto-routed tickets is
    >= target. Ties -> the stricter policy.

    review_budget: minimum share of validation tickets that must go to human review. A
    well-fitted model can reach the accuracy target with every ticket, and then nothing would
    ever be held back - including tickets that belong to no category. The budget raises the
    confidence threshold to the review_budget-quantile of validation confidence. It is chosen
    up front as an operating decision (review capacity), not tuned on test or out-of-scope data."""
    y_val = np.asarray(y_val)
    pred = np.array(labels)[probs_val.argmax(axis=1)]
    best, best_cov = Policy(min_confidence=0.99, min_margin=0.3), -1.0
    for m in margins:
        for c in np.round(np.arange(0.30, 0.991, 0.01), 2):
            pol = Policy(min_confidence=float(c), min_margin=float(m))
            auto = decide(probs_val, pol)
            if not auto.any():
                continue
            if (pred[auto] == y_val[auto]).mean() >= target_accuracy and auto.mean() > best_cov + 1e-9:
                best, best_cov = pol, float(auto.mean())
    if review_budget > 0:
        top = probs_val.max(axis=1)
        floor = float(np.quantile(top, review_budget))
        if floor > best.min_confidence:
            # keep full precision: confidences of a fitted model sit close to 1.0
            best = Policy(min_confidence=round(floor, 4), min_margin=best.min_margin)
    return best


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short = [l.split("/")[0] for l in labels]
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if norm[i, j] > 0.6 else "#1f2937")
    ax.set_xticks(range(len(labels)), short, rotation=20)
    ax.set_yticks(range(len(labels)), short)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
