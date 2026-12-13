"""Data splitting (no leakage), evaluation helpers, model registry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ktc.data import augment_train, find_groups, grouped_split, leakage_report
from ktc.evaluation import choose_policy, decide, reliability
from ktc.metrics import bootstrap_ci, coverage_curve, fit_temperature, macro_f1
from ktc.predictor import Policy
from ktc.registry import load_version, sha256_of, verify

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Hardware", "Software/Kliniksystem", "Access/Identity", "Netzwerk"]


def test_near_duplicates_share_a_group():
    texts = ["Der Kartenleser für die Gesundheitskarte ist kaputt.",
             "Der Kartenleser für die elektronische Gesundheitskarte funktioniert nicht.",
             "VPN trennt sich im Homeoffice."]
    g = find_groups(texts, 0.5)
    assert g[0] == g[1] != g[2]


def test_explicit_groups_are_respected():
    g = find_groups(["Drucker defekt", "WLAN weg", "Passwort vergessen"], 0.99, explicit=["a", "b", "a"])
    assert g[0] == g[2] != g[1]


def test_grouped_split_never_cuts_a_group():
    rng = np.random.default_rng(0)
    labels = [LABELS[i % 4] for i in range(200)]
    groups = list(rng.integers(0, 60, 200))
    sp = grouped_split(labels, groups, seed=1)
    gs = [{groups[i] for i in part} for part in (sp.train, sp.val, sp.test)]
    assert not (gs[0] & gs[1]) and not (gs[0] & gs[2]) and not (gs[1] & gs[2])
    assert sorted(sp.train + sp.val + sp.test) == list(range(200))


def test_augmentation_keeps_origin():
    t, y, origin = augment_train(["Drucker auf der Intensivstation defekt"], ["Hardware"], copies=5, seed=0)
    assert t[0] == "Drucker auf der Intensivstation defekt" and set(origin) == {0} and set(y) == {"Hardware"}


def test_leakage_report_finds_copies():
    r = leakage_report(["Das WLAN auf Station 2 ist weg."], ["Das WLAN auf Station 2 ist weg!"], 0.55)
    assert r["n_above_threshold"] == 1


def test_processed_splits_are_leak_free():
    d = ROOT / "data/processed"
    if not (d / "hospital_test.jsonl").exists():
        pytest.skip("run scripts/prepare_data.py first")
    read = lambda n: [json.loads(l) for l in (d / n).read_text(encoding="utf-8").splitlines()]  # noqa: E731
    tr, va, te = read("hospital_train.jsonl"), read("hospital_val.jsonl"), read("hospital_test.jsonl")
    assert len(tr) + len(va) + len(te) == 600
    g = [{r["split_group"] for r in p} for p in (tr, va, te)]
    assert not (g[0] & g[2]) and not (g[1] & g[2]) and not (g[0] & g[1])
    assert {r["id"] for r in tr + va}.isdisjoint({r["id"] for r in te})


def test_dataset_uses_generic_system_names():
    import re
    text = (ROOT / "data/hospital/tickets.jsonl").read_text(encoding="utf-8").lower()
    for word in ("orbis", "aufgabe"):
        assert not re.search(rf"\b{word}\b", text), word


def test_choose_policy_meets_target_on_validation():
    rng = np.random.default_rng(0)
    y = np.array([LABELS[i % 4] for i in range(400)])
    logits = rng.normal(0, 1, (400, 4))
    logits[np.arange(400), [i % 4 for i in range(400)]] += rng.uniform(0, 4, 400)
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    pol = choose_policy(y, p, LABELS, target_accuracy=0.95)
    auto = decide(p, pol)
    assert (np.array(LABELS)[p.argmax(1)][auto] == y[auto]).mean() >= 0.95 and 0 < auto.mean() < 1


def test_reliability_counts():
    oos = np.full((3, 4), 0.25)
    amb_rows = [{"acceptable": ["Hardware", "Netzwerk"]}]
    amb = np.array([[0.97, 0.01, 0.01, 0.01]])
    r = reliability(oos, amb_rows, amb, LABELS, Policy(0.6, 0.2))
    assert r["out_of_scope"]["sent_to_review"] == 1.0 and r["ambiguous"]["auto_and_acceptable"] == 1


def test_bootstrap_ci_contains_point_estimate():
    y = np.array(["a", "b"] * 50)
    p = y.copy()
    p[:10] = "b"
    est, lo, hi = bootstrap_ci(y, p, lambda a, b: macro_f1(a, b, ["a", "b"]), n=300)
    assert lo <= est <= hi


def test_coverage_curve_is_monotone():
    p = np.random.default_rng(1).dirichlet(np.ones(4), 100)
    rows = coverage_curve([LABELS[i % 4] for i in range(100)], p, LABELS)
    cov = [r["coverage"] for r in rows]
    assert cov == sorted(cov, reverse=True)


def test_temperature_scaling_softens_overconfident_logits():
    y = np.array([0, 1] * 50)
    logits = np.zeros((100, 2))
    logits[np.arange(100), y] = 10.0
    logits[:30] = logits[:30][:, ::-1]            # 30 % confidently wrong
    assert fit_temperature(logits, y) > 1.5


def test_registry_version_and_rollback(tmp_path):
    for v in ("1.0.0", "2.0.0"):
        (tmp_path / "models" / v).mkdir(parents=True)
        (tmp_path / "models" / v / "model.onnx").write_bytes(v.encode())
    reg = {"active": "2.0.0", "versions": {
        v: {"path": f"models/{v}", "sha256": sha256_of(tmp_path / "models" / v / "model.onnx"),
            "policy": {"min_confidence": 0.7}} for v in ("1.0.0", "2.0.0")}}
    f = tmp_path / "models" / "registry.json"
    f.write_text(json.dumps(reg))
    assert load_version(f).version == "2.0.0"
    old = load_version(f, "1.0.0")                       # rollback = choose the previous version
    verify(old)
    assert old.policy.min_confidence == 0.7
    (tmp_path / "models" / "1.0.0" / "model.onnx").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        verify(old)
    with pytest.raises(KeyError):
        load_version(f, "9.9.9")
