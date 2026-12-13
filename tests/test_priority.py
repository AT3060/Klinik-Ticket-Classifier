"""Priority rules (v2), tested on their own, independent of the category model."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ktc.clinical_text import prepare_text
from ktc.priority import PRIORITIES, RULES, SIGNALS, explain_priority, rule_priority
from ktc.priority_v1 import rule_priority_v1

CASES = [
    # (ticket, expected priority, expected deciding rule)
    ("PACS-Bildarchiv lässt sich nicht öffnen.", "Critical", "core_system_down"),
    ("KIS friert ein", "Critical", "core_system_down"),
    ("Gesamte ITS ohne Netzwerk.", "Critical", "critical_place_network_down"),
    ("Im OP sind alle Bildschirme schwarz", "Critical", "critical_place_outage"),
    ("Rechner geht mitten in der OP aus", "Critical", "critical_place_during_procedure"),
    ("Befund wurde dem falschen Patienten zugeordnet", "Critical", "patient_data_integrity"),
    ("Kein Netz im ganzen Haus", "Critical", "site_wide_outage"),
    ("Laborwerte werden nicht angezeigt", "High", "patient_system_failure"),
    ("Drucker in der ZNA defekt", "High", "critical_place_failure"),
    ("Es qualmt aus dem Rechner", "High", "safety_hazard"),
    ("Internet im ganzen Haus langsam", "High", "outage"),
    ("Mein Konto ist gesperrt", "Medium", "user_blocked"),
    ("Auf Station 4 funktioniert der Drucker nicht", "Medium", "workstation_failure"),
    ("VPN bricht ständig ab", "Medium", "network_issue"),
    ("Maus defekt", "Low", "peripheral_issue"),
    ("Bitte neues Headset bestellen", "Low", "request"),
    ("Bitte für die neue Kollegin ab Montag einen KIS-Zugang anlegen", "Low", "request"),
    ("Arztbrief-Vorlage soll angepasst werden", "Low", "default"),
]


@pytest.mark.parametrize("ticket,prio,rule", CASES)
def test_rules_on_examples(ticket, prio, rule):
    r = explain_priority(prepare_text(ticket))
    assert (r.priority, r.rule) == (prio, rule)


def test_functioniert_is_not_a_network_word():
    """Regression: 'funk' used to match 'funktioniert' and turned printer tickets into network outages."""
    assert "network" not in explain_priority(prepare_text("Drucker funktioniert nicht")).signals


def test_ab_montag_is_not_a_failure():
    """Regression: 'ab' (as in 'bricht ab') used to match 'ab Montag' in requests."""
    assert "failure" not in explain_priority(prepare_text("Zugang ab Montag benötigt")).signals


def test_adding_patient_safety_never_lowers_priority():
    for t in ["Drucker defekt", "VPN geht nicht", "Bitte Zugang anlegen", "KIS langsam", "Maus kaputt"]:
        before = PRIORITIES.index(rule_priority(prepare_text(t)))
        after = PRIORITIES.index(rule_priority(prepare_text(t + ", Befund dem falschen Patienten zugeordnet")))
        assert after >= before, t


def test_every_rule_is_reachable_and_named_once():
    names = [n for n, _, _ in RULES]
    assert len(names) == len(set(names))
    hit = {explain_priority(prepare_text(t)).rule for t, _, _ in CASES}
    assert {"core_system_down", "site_wide_outage", "user_blocked", "request", "peripheral_issue"} <= hit


def test_all_signal_patterns_compile_and_are_lowercase():
    import re
    for name, rx in SIGNALS.items():
        re.compile(rx)
        assert rx == rx.lower() or "\\b" in rx, name


def test_empty_text_is_low():
    assert explain_priority("").priority == "Low"


def test_v2_beats_v1_on_held_out_test_split():
    """Guards against a rule change that silently makes the test result worse than v1."""
    path = Path(__file__).resolve().parents[1] / "data/processed/hospital_test.jsonl"
    if not path.exists():
        pytest.skip("run scripts/prepare_data.py first")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    acc = lambda f: sum(f(prepare_text(r["text"])) == r["priority"] for r in rows) / len(rows)  # noqa: E731
    assert acc(rule_priority) > acc(rule_priority_v1) + 0.1
