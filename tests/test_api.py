"""API: validation, auth, privacy of logs and errors, failures, concurrency, feedback."""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor

from conftest import DESK, MON, FakeBackend

SECRET_TEXT = "Frau Müller (geb. 03.04.1956) kann im KIS ihre Befunde nicht öffnen"


def test_health_needs_no_key(make_client):
    c, _ = make_client()
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/ready").json()["model_version"] == "test-1.0"


def test_classify_happy_path(make_client):
    c, _ = make_client()
    r = c.post("/v1/classify", json={"text": "PACS lässt sich nicht öffnen", "ticket_id": "T-1"}, headers=DESK)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "auto" and body["category"] == "Software/Kliniksystem"
    assert body["priority"] == "Critical" and body["priority_rule"] == "core_system_down"
    assert body["model_version"] == "test-1.0" and r.headers["X-Request-ID"] == body["request_id"]
    assert "prepared_text" not in body


def test_uncertain_ticket_goes_to_review(make_client):
    c, _ = make_client()
    body = c.post("/v1/classify", json={"text": "Drucker im WLAN nicht erreichbar"}, headers=DESK).json()
    assert body["decision"] == "review" and body["category"] is None
    assert body["suggestion"] in {"Hardware", "Netzwerk"}


def test_unusable_text_is_invalid_not_error(make_client):
    c, _ = make_client()
    body = c.post("/v1/classify", json={"text": "1234 !!!"}, headers=DESK).json()
    assert body["decision"] == "invalid" and body["category"] is None


def test_auth(make_client):
    c, _ = make_client()
    assert c.post("/v1/classify", json={"text": "x"}).status_code == 401
    assert c.post("/v1/classify", json={"text": "Maus"}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/v1/classify", json={"text": "Maus"}, headers=MON).status_code == 403   # monitor role only
    assert c.get("/metrics", headers=DESK).status_code == 403
    assert c.get("/metrics", headers=MON).status_code == 200
    assert c.get("/v1/model", headers={"X-API-Key": "admin-secret"}).status_code == 200    # admin can do all


def test_validation_errors(make_client):
    c, _ = make_client(max_chars=100)
    assert c.post("/v1/classify", json={}, headers=DESK).status_code == 422
    assert c.post("/v1/classify", json={"text": "   "}, headers=DESK).status_code == 422
    assert c.post("/v1/classify", json={"text": 42}, headers=DESK).status_code == 422
    assert c.post("/v1/classify", json={"text": "a\x00b"}, headers=DESK).status_code == 422
    assert c.post("/v1/classify", json={"text": "Maus", "ticket_id": "../etc"}, headers=DESK).status_code == 422
    assert c.post("/v1/classify", json={"text": "x" * 101}, headers=DESK).status_code == 413
    assert c.post("/v1/classify", content=b"not json", headers={**DESK, "Content-Type": "application/json"}).status_code == 422


def test_validation_error_does_not_echo_text(make_client):
    c, _ = make_client()
    r = c.post("/v1/classify", json={"text": SECRET_TEXT, "ticket_id": "bad id!"}, headers=DESK)
    assert r.status_code == 422
    assert "Müller" not in r.text and "1956" not in r.text


def test_logs_contain_no_ticket_text(make_client, caplog):
    c, _ = make_client()
    logger = logging.getLogger("ktc")
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="ktc"):
            c.post("/v1/classify", json={"text": SECRET_TEXT}, headers=DESK)
    finally:
        logger.removeHandler(caplog.handler)
    joined = " ".join(r.getMessage() + json.dumps(getattr(r, "fields", {}), ensure_ascii=False)
                      for r in caplog.records)
    assert "prediction" in joined
    for secret in ("Müller", "1956", "Befunde", "desk-secret"):
        assert secret not in joined


def test_model_failure_returns_500_and_is_counted(make_client):
    c, _ = make_client(FakeBackend(fail=True))
    r = c.post("/v1/classify", json={"text": "Maus defekt"}, headers=DESK)
    assert r.status_code == 500 and "crashed" not in r.text
    m = c.get("/metrics", headers=MON).text
    assert 'ktc_failures_total{reason="model_error"} 1.0' in m


def test_timeout_returns_504(make_client):
    c, _ = make_client(FakeBackend(delay=0.5), timeout_s=0.1)
    assert c.post("/v1/classify", json={"text": "Maus defekt"}, headers=DESK).status_code == 504


def test_concurrent_requests_all_answered(make_client):
    backend = FakeBackend(delay=0.02)
    c, _ = make_client(backend, max_concurrency=4, queue_wait_s=5)
    texts = ["Maus defekt", "VPN geht nicht", "Passwort vergessen", "KIS hängt"] * 10
    with ThreadPoolExecutor(16) as ex:
        codes = list(ex.map(lambda t: c.post("/v1/classify", json={"text": t}, headers=DESK).status_code, texts))
    assert codes == [200] * len(texts) and backend.calls == len(texts)


def test_overload_returns_503_quickly(make_client):
    c, _ = make_client(FakeBackend(delay=0.4), max_concurrency=1, queue_wait_s=0.05)
    with ThreadPoolExecutor(4) as ex:
        codes = sorted(ex.map(lambda _: c.post("/v1/classify", json={"text": "Maus"}, headers=DESK).status_code,
                              range(4)))
    assert 200 in codes and 503 in codes


def test_batch(make_client):
    c, _ = make_client(max_batch=3)
    r = c.post("/v1/classify/batch", json={"tickets": [{"text": "Maus defekt"}, {"text": "Internet weg"}]}, headers=DESK)
    assert r.status_code == 200 and [p["category"] for p in r.json()] == ["Hardware", "Netzwerk"]
    many = {"tickets": [{"text": "Maus"}] * 4}
    assert c.post("/v1/classify/batch", json=many, headers=DESK).status_code == 413


def test_feedback_roundtrip(make_client):
    c, s = make_client()
    rid = c.post("/v1/classify", json={"text": f"{SECRET_TEXT}, Drucker"}, headers=DESK).json()["request_id"]
    r = c.post("/v1/feedback", json={"request_id": rid, "correct_category": "Software/Kliniksystem",
                                     "comment": "Anruf von Herr Meier, Tel. 0541 123456"}, headers=DESK)
    assert r.status_code == 200
    rec = json.loads(s.feedback_file.read_text().splitlines()[0])
    assert rec["correct_category"] == "Software/Kliniksystem" and rec["model_version"] == "test-1.0"
    stored = json.dumps(rec, ensure_ascii=False)
    for secret in ("Müller", "1956", "Meier", "123456"):
        assert secret not in stored
    assert 'ktc_feedback_total{agrees="' in c.get("/metrics", headers=MON).text


def test_feedback_validation(make_client):
    c, _ = make_client()
    assert c.post("/v1/feedback", json={"request_id": "nope", "correct_category": "Hardware"}, headers=DESK).status_code == 404
    assert c.post("/v1/feedback", json={"request_id": "x"}, headers=DESK).status_code == 422
    assert c.post("/v1/feedback", json={"request_id": "x", "correct_category": "Drucker"}, headers=DESK).status_code == 422


def test_rate_limit(make_client):
    c, _ = make_client(rate_per_minute=3)
    codes = [c.post("/v1/classify", json={"text": "Maus"}, headers=DESK).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_metrics_track_quality(make_client):
    c, _ = make_client()
    c.post("/v1/classify", json={"text": "Maus defekt"}, headers=DESK)
    c.post("/v1/classify", json={"text": "Drucker im WLAN"}, headers=DESK)
    m = c.get("/metrics", headers=MON).text
    assert 'decision="auto"' in m and 'decision="review"' in m and "ktc_confidence_bucket" in m
