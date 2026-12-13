"""Leak-free data splitting.

Order of operations (the order is the point):
    1. load raw tickets
    2. group related tickets (same incident written twice, paraphrases, templates)
    3. split by GROUP, stratified by label  -> train / val / test
    4. augment ONLY the training split
Augmenting before splitting puts noisy copies of a test ticket into training, and
splitting without groups puts a paraphrase of a test ticket into training; both make
test scores look better than they are.

Groups come from two sources:
* an explicit `group` column, if the data has one (preferred: written by the author);
* otherwise near-duplicate detection on character 4-grams (cosine >= threshold),
  joined transitively with union-find.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from .clinical_text import augment, normalize


def similarity_matrix(a: list[str], b: list[str] | None = None) -> np.ndarray:
    docs = [normalize(t).lower() for t in a + (b or [])]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), sublinear_tf=True).fit(docs)
    A = vec.transform([normalize(t).lower() for t in a])
    B = A if b is None else vec.transform([normalize(t).lower() for t in b])
    return (A @ B.T).toarray()


def find_groups(texts: list[str], threshold: float = 0.55, explicit: list[str] | None = None) -> list[int]:
    """Union-find over (a) the explicit group labels and (b) pairs of tickets with
    char-4-gram cosine >= threshold. Returns one integer group id per ticket."""
    parent = list(range(len(texts)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        parent[root(i)] = root(j)

    if explicit is not None:
        first: dict[str, int] = {}
        for i, g in enumerate(explicit):
            if g in first:
                join(i, first[g])
            else:
                first[g] = i
    S = similarity_matrix(texts)
    for i, j in zip(*np.where(np.triu(S, 1) >= threshold)):
        join(int(i), int(j))
    roots = {r: k for k, r in enumerate(dict.fromkeys(root(i) for i in range(len(texts))))}
    return [roots[root(i)] for i in range(len(texts))]


@dataclass
class Split:
    train: list[int]
    val: list[int]
    test: list[int]


def grouped_split(labels: list[str], groups: list[int], test_frac: float = 0.2, val_frac: float = 0.15,
                  seed: int = 42) -> Split:
    """Stratified by label, never cutting a group in two."""
    idx = np.arange(len(labels))
    y, g = np.asarray(labels), np.asarray(groups)
    k = max(2, round(1 / test_frac))
    tr_val, te = next(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(idx, y, g))
    k2 = max(2, round((1 - test_frac) / val_frac))
    tr, va = next(StratifiedGroupKFold(k2, shuffle=True, random_state=seed + 1)
                  .split(tr_val, y[tr_val], g[tr_val]))
    return Split(sorted(tr_val[tr].tolist()), sorted(tr_val[va].tolist()), sorted(te.tolist()))


def leakage_report(train_texts: list[str], test_texts: list[str], threshold: float = 0.55) -> dict:
    """For every test ticket: its most similar training ticket. Should find nothing above threshold."""
    if not train_texts or not test_texts:
        return {"max_similarity": 0.0, "n_above_threshold": 0, "pairs": []}
    S = similarity_matrix(test_texts, train_texts)
    best = S.max(axis=1)
    arg = S.argmax(axis=1)
    pairs = [{"test": i, "train": int(arg[i]), "similarity": round(float(best[i]), 3)}
             for i in np.argsort(-best) if best[i] >= threshold]
    return {"max_similarity": round(float(best.max()), 3), "n_above_threshold": len(pairs), "pairs": pairs}


def augment_train(texts: list[str], labels: list[str], copies: int = 3, seed: int = 0):
    """Called on the TRAINING split only. Returns originals + `copies` noisy variants each,
    with the index of the original so a variant can always be traced back."""
    rng = random.Random(seed)
    out_t, out_y, origin = [], [], []
    for i, (t, y) in enumerate(zip(texts, labels)):
        out_t.append(t); out_y.append(y); origin.append(i)
        seen = {t}
        for _ in range(copies):
            v = augment(t, rng)
            if v not in seen:
                seen.add(v)
                out_t.append(v); out_y.append(y); origin.append(i)
    return out_t, out_y, origin
