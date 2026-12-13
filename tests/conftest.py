"""Shared fixtures: a fake model backend so API and policy tests run without the ONNX file."""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ktc.api import Settings, create_app  # noqa: E402
from ktc.predictor import LABELS_DEFAULT, Policy, TicketClassifier  # noqa: E402

KEYWORDS = [
    (r"drucker|maus|monitor|tastatur|bildschirm", 0),
    (r"pacs|kis|software|programm", 1),
    (r"passwort|zugang|konto|anmeld|account", 2),
    (r"wlan|netz|vpn|internet|lan", 3),
]


class FakeBackend:
    """Keyword model with controllable confidence; can be made slow or broken."""
    labels = LABELS_DEFAULT

    def __init__(self, delay: float = 0.0, fail: bool = False):
        self.delay, self.fail, self.calls = delay, fail, 0

    def logits(self, prepared: list[str]) -> np.ndarray:
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("onnx session crashed")
        out = np.zeros((len(prepared), 4))
        for i, t in enumerate(prepared):
            hits = [c for rx, c in KEYWORDS if re.search(rx, t.lower())]
            if len(hits) == 1:
                out[i, hits[0]] = 5.0          # confident
            elif len(hits) > 1:
                out[i, hits[0]] = out[i, hits[1]] = 2.0   # tie -> review
        return out


KEYS = "desk:desk-secret:classify+feedback,grafana:mon-secret:monitor,ops:admin-secret:admin"
DESK = {"X-API-Key": "desk-secret"}
MON = {"X-API-Key": "mon-secret"}


@pytest.fixture
def make_client(tmp_path):
    from fastapi.testclient import TestClient

    def _make(backend=None, **settings_kw):
        s = Settings(api_keys=Settings.parse_keys(KEYS), feedback_file=tmp_path / "fb.jsonl", **settings_kw)
        clf = TicketClassifier(backend or FakeBackend(), Policy())
        app = create_app(clf, "test-1.0", s)
        return TestClient(app), s
    return _make
