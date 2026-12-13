"""Preprocessing: abbreviations, PII masking, unusable input."""
from __future__ import annotations

import random

import pytest

from ktc.clinical_text import augment, mask_pii, prepare_text


def test_abbreviation_annotated_once():
    assert prepare_text("PACS geht nicht") == "PACS (Bildarchivierungssystem) geht nicht"
    assert prepare_text("ITS Intensivstation") .count("Intensivstation") == 1


def test_compound_kept_together():
    assert prepare_text("OP-Plan lädt nicht").startswith("OP-Plan (Operationssaal)")


def test_ambiguous_abbreviation_not_expanded():
    assert prepare_text("KS Termin fehlt") == "KS Termin fehlt"


@pytest.mark.parametrize("raw,secret", [
    ("Mail an max.mustermann@klinik.de", "mustermann"),
    ("Pat. Schulz, geb. 03.04.1956", "1956"),
    ("Rückruf unter 0541 1234567", "1234567"),
    ("Fallnummer 123456 betroffen", "123456"),
    ("Frau Schmidt kann nicht drucken", "Schmidt"),
])
def test_pii_masked(raw, secret):
    assert secret not in prepare_text(raw)


@pytest.mark.parametrize("bad", [None, 42, "", "   ", "1234", "!!!"])
def test_unusable_input_returns_empty(bad):
    assert prepare_text(bad) == ""


def test_augment_is_deterministic_with_seed():
    t = "Drucker auf der Intensivstation druckt nicht"
    assert augment(t, random.Random(3)) == augment(t, random.Random(3))


def test_mask_pii_idempotent():
    t = mask_pii("Frau Schmidt, Tel. 0541 1234567")
    assert mask_pii(t) == t
