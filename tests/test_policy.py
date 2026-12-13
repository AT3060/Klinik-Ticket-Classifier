"""Decision policy: thresholds, margin, temperature, invalid input."""
from __future__ import annotations

import numpy as np

from conftest import FakeBackend
from ktc.predictor import Policy, TicketClassifier, softmax


def make(policy=None):
    return TicketClassifier(FakeBackend(), policy or Policy())


def test_confident_is_auto():
    p = make().classify("Maus defekt")
    assert p.decision == "auto" and p.category == "Hardware" and p.confidence > 0.9


def test_tie_goes_to_review_with_suggestion():
    p = make().classify("Drucker im WLAN")
    assert p.decision == "review" and p.category is None and p.suggestion and p.margin < 0.2


def test_no_signal_goes_to_review():
    p = make().classify("Die Kantine hat heute geschlossen")      # out of scope: uniform logits
    assert p.decision == "review" and abs(p.confidence - 0.25) < 1e-6


def test_thresholds_are_respected():
    strict = make(Policy(min_confidence=0.999, min_margin=0.0)).classify("Maus defekt")
    assert strict.decision == "review"
    loose = make(Policy(min_confidence=0.0, min_margin=0.0)).classify("Drucker im WLAN")
    assert loose.decision == "auto"


def test_temperature_lowers_confidence():
    hot = make(Policy(temperature=3.0)).classify("Maus defekt").confidence
    cold = make(Policy(temperature=1.0)).classify("Maus defekt").confidence
    assert hot < cold


def test_invalid_input():
    p = make().classify("12345")
    assert p.decision == "invalid" and p.probabilities == {}


def test_batch_keeps_order_and_skips_empty():
    clf = make()
    out = clf.classify_batch(["Internet weg", "", "Passwort vergessen"])
    assert [o.decision for o in out] == ["auto", "invalid", "auto"]
    assert [o.category for o in out] == ["Netzwerk", None, "Access/Identity"]


def test_softmax_rows_sum_to_one():
    s = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(s.sum(axis=1), 1.0)
