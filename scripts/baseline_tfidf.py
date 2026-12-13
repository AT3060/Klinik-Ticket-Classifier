"""TF-IDF + logistic regression baselines on the SAME splits as the transformer.

    python scripts/baseline_tfidf.py           # after scripts/prepare_data.py

1. 5-fold grouped cross-validation on train+val  -> mean ± sd macro-F1 (model selection view)
2. fit on train, choose the decision policy on val, evaluate ONCE on test
3. reliability: out-of-scope and ambiguous tickets under that policy
Writes results/baselines/*.json and confusion-matrix PNGs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ktc.clinical_text import prepare_text  # noqa: E402
from ktc.evaluation import choose_policy, evaluate, reliability  # noqa: E402
from ktc.metrics import macro_f1  # noqa: E402
from scripts.prepare_data import LABELS, read_jsonl  # noqa: E402

BASELINES = {
    "tfidf_word": lambda: TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
    "tfidf_word_char": lambda: FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True))]),
}


def model(vec):
    return Pipeline([("vec", vec()), ("clf", LogisticRegression(C=10, class_weight="balanced", max_iter=3000))])


def X(rows):
    return [prepare_text(r["text"]) or "leer" for r in rows]


def probs_in_label_order(clf, texts) -> np.ndarray:
    p = clf.predict_proba(texts)
    order = [list(clf.classes_).index(l) for l in LABELS]
    return p[:, order]


def main() -> None:
    d = Path("data/processed")
    out = Path("results/baselines")
    trainval = read_jsonl(d / "hospital_trainval.jsonl")
    train, val, test = (read_jsonl(d / f"hospital_{s}.jsonl") for s in ("train", "val", "test"))
    oos, amb = read_jsonl(d / "out_of_scope.jsonl"), read_jsonl(d / "ambiguous.jsonl")
    summary = {}
    for name, vec in BASELINES.items():
        # ---- 1) grouped cross-validation
        folds = sorted({r["fold"] for r in trainval})
        cv = []
        for k in folds:
            tr = [r for r in trainval if r["fold"] != k]
            va = [r for r in trainval if r["fold"] == k]
            clf = model(vec).fit(X(tr), [r["label"] for r in tr])
            cv.append(macro_f1([r["label"] for r in va], clf.predict(X(va)), LABELS))
        # ---- 2) final model: train -> policy on val -> test once
        clf = model(vec).fit(X(train), [r["label"] for r in train])
        p_val = probs_in_label_order(clf, X(val))
        policy = choose_policy([r["label"] for r in val], p_val, LABELS)
        res = evaluate(test, probs_in_label_order(clf, X(test)), LABELS, out, f"{name}_test", policy)
        rel = reliability(probs_in_label_order(clf, X(oos)), amb, probs_in_label_order(clf, X(amb)), LABELS, policy)
        summary[name] = {"cv_macro_f1_mean": round(float(np.mean(cv)), 4), "cv_macro_f1_sd": round(float(np.std(cv)), 4),
                         "cv_folds": [round(v, 4) for v in cv],
                         "test_macro_f1": res["macro_f1"], "test_macro_f1_ci95": res["macro_f1_ci95"],
                         "test_accuracy": res["accuracy"], "by_style": res["by_style"],
                         "policy": res["policy"], "reliability": rel}
        print(f"{name:16s} CV {np.mean(cv):.3f} ± {np.std(cv):.3f} | test {res['macro_f1']:.3f} "
              f"[{res['macro_f1_ci95'][0]:.3f}, {res['macro_f1_ci95'][1]:.3f}] | "
              f"auto {res['policy']['auto_rate']:.0%} @ {res['policy']['accuracy_on_auto']} | "
              f"OOS→review {rel['out_of_scope']['sent_to_review']:.0%}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
