"""REST API for the ticket classifier.

    uvicorn ktc.api:app --host 0.0.0.0 --port 8000

Security and operations, in short:
* Every endpoint except /health needs an API key (header X-API-Key) with a role:
  classify, feedback, monitor or admin. Keys come from KTC_API_KEYS and are compared
  in constant time; only a key's NAME ever appears in logs.
* Ticket text is never logged and never echoed in error messages (FastAPI's default
  validation errors would echo the input, so they are replaced). Logs carry a short
  hash and the length of the text, the decision, confidence and latency.
* Inference runs in a thread pool behind a concurrency limit; when it is full the API
  answers 503 quickly instead of queueing without bound, and slow calls end with 504.
* /metrics exposes Prometheus metrics for quality (review rate, confidence, feedback
  agreement) and failures, not only latency.
* POST /v1/feedback lets the service desk correct a prediction; corrections are stored
  for the next training round together with the model version that made the mistake.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .clinical_text import prepare_text
from .predictor import LABELS_DEFAULT, Prediction, TicketClassifier
from .priority import PRIORITIES

# --------------------------------------------------------------------------- logging

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "level": record.levelname, "event": record.getMessage()}
        out.update(getattr(record, "fields", {}))
        return json.dumps(out, ensure_ascii=False)


def get_logger() -> logging.Logger:
    log = logging.getLogger("ktc")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
        log.setLevel(os.getenv("KTC_LOG_LEVEL", "INFO"))
        log.propagate = False
    return log


def text_fingerprint(text: str) -> str:
    """Short, non-reversible id to correlate log lines; never the text itself."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- settings

@dataclass
class ApiKey:
    name: str
    digest: bytes
    roles: frozenset[str]


@dataclass
class Settings:
    api_keys: list[ApiKey] = field(default_factory=list)
    max_chars: int = 2000
    max_batch: int = 32
    max_concurrency: int = 4
    queue_wait_s: float = 2.0
    timeout_s: float = 10.0
    feedback_file: Path = Path("feedback/feedback.jsonl")
    rate_per_minute: int = 600

    @staticmethod
    def parse_keys(spec: str) -> list[ApiKey]:
        """KTC_API_KEYS="desk:secret1:classify+feedback,grafana:secret2:monitor,ops:secret3:admin" """
        keys = []
        for item in filter(None, (s.strip() for s in spec.split(","))):
            name, key, roles = item.split(":", 2)
            keys.append(ApiKey(name, hashlib.sha256(key.encode()).digest(), frozenset(roles.split("+"))))
        return keys

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(api_keys=cls.parse_keys(os.getenv("KTC_API_KEYS", "")),
                   max_chars=int(os.getenv("KTC_MAX_CHARS", 2000)),
                   max_batch=int(os.getenv("KTC_MAX_BATCH", 32)),
                   max_concurrency=int(os.getenv("KTC_MAX_CONCURRENCY", 4)),
                   queue_wait_s=float(os.getenv("KTC_QUEUE_WAIT_S", 2.0)),
                   timeout_s=float(os.getenv("KTC_TIMEOUT_S", 10.0)),
                   feedback_file=Path(os.getenv("KTC_FEEDBACK_FILE", "feedback/feedback.jsonl")),
                   rate_per_minute=int(os.getenv("KTC_RATE_PER_MINUTE", 600)))


# --------------------------------------------------------------------------- schemas

Category = Literal["Hardware", "Software/Kliniksystem", "Access/Identity", "Netzwerk"]
Priority = Literal["Low", "Medium", "High", "Critical"]


class TicketIn(BaseModel):
    text: str = Field(..., description="Ticket text in German", min_length=1)
    ticket_id: str | None = Field(None, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")

    @field_validator("text")
    @classmethod
    def _text_ok(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text is empty")
        if "\x00" in v:
            raise ValueError("text contains a NUL byte")
        return v


class BatchIn(BaseModel):
    tickets: list[TicketIn] = Field(..., min_length=1)


class PredictionOut(BaseModel):
    request_id: str
    ticket_id: str | None
    decision: Literal["auto", "review", "invalid"]
    category: str | None
    suggestion: str | None
    confidence: float
    margin: float
    probabilities: dict[str, float]
    priority: Priority
    priority_rule: str
    priority_signals: list[str]
    model_version: str


class FeedbackIn(BaseModel):
    request_id: str = Field(..., max_length=64)
    correct_category: Category | None = None
    correct_priority: Priority | None = None
    comment: str | None = Field(None, max_length=500)


# --------------------------------------------------------------------------- metrics

class Metrics:
    def __init__(self) -> None:
        self.registry = r = CollectorRegistry()
        self.requests = Counter("ktc_requests_total", "HTTP requests", ["endpoint", "status"], registry=r)
        self.predictions = Counter("ktc_predictions_total", "Predictions by outcome",
                                   ["decision", "category", "priority", "model_version"], registry=r)
        self.latency = Histogram("ktc_inference_seconds", "Model inference time per call",
                                 buckets=(.01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10), registry=r)
        self.confidence = Histogram("ktc_confidence", "Top-1 probability",
                                    buckets=(.3, .4, .5, .6, .7, .8, .9, .95, .99, 1.0), registry=r)
        self.failures = Counter("ktc_failures_total", "Failed requests by reason", ["reason"], registry=r)
        self.feedback = Counter("ktc_feedback_total", "Human feedback", ["field", "agrees"], registry=r)
        self.in_flight = Gauge("ktc_inflight", "Inference calls running", registry=r)


# --------------------------------------------------------------------------- app

class RecentPredictions:
    """request_id -> prediction summary (no text), so feedback can be joined to it."""

    def __init__(self, size: int = 10_000):
        self.size, self.data, self.lock = size, OrderedDict(), threading.Lock()

    def put(self, rid: str, summary: dict) -> None:
        with self.lock:
            self.data[rid] = summary
            while len(self.data) > self.size:
                self.data.popitem(last=False)

    def get(self, rid: str) -> dict | None:
        with self.lock:
            return self.data.get(rid)


class RateLimiter:
    """Fixed one-minute window per key name; enough to stop a runaway client."""

    def __init__(self, per_minute: int):
        self.per_minute, self.counts, self.lock = per_minute, {}, threading.Lock()

    def allow(self, key: str) -> bool:
        window = int(time.time() // 60)
        with self.lock:
            w, n = self.counts.get(key, (window, 0))
            if w != window:
                w, n = window, 0
            if n >= self.per_minute:
                return False
            self.counts[key] = (w, n + 1)
            return True


def create_app(classifier: TicketClassifier | None, model_version: str, settings: Settings,
               model_info: dict | None = None, loader=None) -> FastAPI:
    """classifier may be None when `loader` (a zero-argument callable) loads it at startup."""
    log = get_logger()
    metrics = Metrics()
    recent = RecentPredictions()
    limiter = RateLimiter(settings.rate_per_minute)
    state = {"clf": classifier, "ready": classifier is not None}
    # threading semaphore: independent of the event loop, so it also holds across workers' threads
    sem = threading.BoundedSemaphore(settings.max_concurrency)

    @asynccontextmanager
    async def lifespan(_app):
        if loader is not None and state["clf"] is None:
            t = time.perf_counter()
            state["clf"] = await run_in_threadpool(loader)
            state["ready"] = True
            log.info("model_loaded", extra={"fields": {"model_version": model_version,
                                                        "seconds": round(time.perf_counter() - t, 2)}})
        yield

    app = FastAPI(title="Klinik-Ticket-Classifier API", version=__version__, lifespan=lifespan)

    # ---- auth -------------------------------------------------------------
    def require(role: str):
        def dep(request: Request, x_api_key: str | None = Header(None)) -> str:
            if not x_api_key:
                raise HTTPException(401, "missing X-API-Key")
            digest = hashlib.sha256(x_api_key.encode()).digest()
            key = next((k for k in settings.api_keys if hmac.compare_digest(k.digest, digest)), None)
            if key is None:
                metrics.failures.labels("auth").inc()
                raise HTTPException(401, "invalid API key")
            if role not in key.roles and "admin" not in key.roles:
                raise HTTPException(403, f"key '{key.name}' lacks role '{role}'")
            if not limiter.allow(key.name):
                metrics.failures.labels("rate_limit").inc()
                raise HTTPException(429, "rate limit exceeded")
            request.state.client = key.name
            return key.name
        return dep

    # ---- request id + access log -----------------------------------------
    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        if not (len(rid) <= 64 and all(c.isalnum() or c in "-_" for c in rid)):
            rid = uuid.uuid4().hex
        request.state.rid = rid
        t = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            metrics.requests.labels(request.url.path, str(status)).inc()
            log.info("request", extra={"fields": {
                "request_id": rid, "method": request.method, "path": request.url.path, "status": status,
                "client": getattr(request.state, "client", None),
                "ms": round((time.perf_counter() - t) * 1000, 1)}})
        response.headers["X-Request-ID"] = rid
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Default handler echoes the input (= ticket text). Return field names and reasons only.
        metrics.failures.labels("validation").inc()
        errors = [{"field": ".".join(str(p) for p in e["loc"]), "error": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors, "request_id": request.state.rid})

    # ---- inference --------------------------------------------------------
    async def run_model(texts: list[str]) -> list[Prediction]:
        if not state["ready"]:
            metrics.failures.labels("not_ready").inc()
            raise HTTPException(503, "model not loaded yet")
        if not await run_in_threadpool(sem.acquire, True, settings.queue_wait_s):
            metrics.failures.labels("overloaded").inc()
            raise HTTPException(503, "service busy, retry later")
        metrics.in_flight.inc()
        t = time.perf_counter()
        job = asyncio.ensure_future(run_in_threadpool(state["clf"].classify_batch, texts))
        # the slot is freed when the model call really ends, even after a timeout answer
        job.add_done_callback(lambda _f: (_f.cancelled() or _f.exception(), metrics.in_flight.dec(), sem.release(),
                                          metrics.latency.observe(time.perf_counter() - t)))
        try:
            return await asyncio.wait_for(asyncio.shield(job), timeout=settings.timeout_s)
        except asyncio.TimeoutError:
            metrics.failures.labels("timeout").inc()
            raise HTTPException(504, "inference timed out")
        except Exception as exc:                                    # model or runtime failure
            metrics.failures.labels("model_error").inc()
            log.error("inference_failed", extra={"fields": {"error": type(exc).__name__}})
            raise HTTPException(500, "inference failed")

    def to_out(rid: str, t: TicketIn, p: Prediction) -> PredictionOut:
        metrics.predictions.labels(p.decision, p.category or "-", p.priority, model_version).inc()
        if p.decision != "invalid":
            metrics.confidence.observe(p.confidence)
        recent.put(rid, {"decision": p.decision, "category": p.category, "suggestion": p.suggestion,
                         "priority": p.priority, "model_version": model_version,
                         "prepared_text": p.prepared_text})
        log.info("prediction", extra={"fields": {
            "request_id": rid, "text_sha": text_fingerprint(t.text), "chars": len(t.text),
            "decision": p.decision, "suggestion": p.suggestion, "confidence": p.confidence,
            "priority": p.priority, "priority_rule": p.priority_rule, "model_version": model_version}})
        return PredictionOut(request_id=rid, ticket_id=t.ticket_id, model_version=model_version,
                             **{k: v for k, v in p.to_dict().items() if k != "prepared_text"})

    def check_length(t: TicketIn) -> None:
        if len(t.text) > settings.max_chars:
            metrics.failures.labels("validation").inc()
            raise HTTPException(413, f"text longer than {settings.max_chars} characters")

    # ---- endpoints --------------------------------------------------------
    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        if not state["ready"]:
            return JSONResponse(status_code=503, content={"status": "loading"})
        return {"status": "ready", "model_version": model_version}

    @app.get("/v1/model", dependencies=[Depends(require("monitor"))])
    async def model():
        return {"model_version": model_version, "api_version": __version__,
                "labels": state["clf"].labels if state["clf"] else LABELS_DEFAULT,
                "priorities": PRIORITIES,
                "policy": state["clf"].policy.__dict__ if state["clf"] else None,
                **(model_info or {})}

    @app.post("/v1/classify", response_model=PredictionOut, dependencies=[Depends(require("classify"))])
    async def classify(t: TicketIn, request: Request):
        check_length(t)
        (p,) = await run_model([t.text])
        return to_out(request.state.rid, t, p)

    @app.post("/v1/classify/batch", response_model=list[PredictionOut],
              dependencies=[Depends(require("classify"))])
    async def classify_batch(b: BatchIn, request: Request):
        if len(b.tickets) > settings.max_batch:
            raise HTTPException(413, f"at most {settings.max_batch} tickets per batch")
        for t in b.tickets:
            check_length(t)
        preds = await run_model([t.text for t in b.tickets])
        base = request.state.rid
        return [to_out(f"{base}-{i}", t, p) for i, (t, p) in enumerate(zip(b.tickets, preds))]

    @app.post("/v1/feedback", dependencies=[Depends(require("feedback"))])
    async def feedback(f: FeedbackIn, request: Request):
        if f.correct_category is None and f.correct_priority is None:
            raise HTTPException(422, "give correct_category and/or correct_priority")
        pred = recent.get(f.request_id)
        if pred is None:
            raise HTTPException(404, "unknown or expired request_id")
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "request_id": f.request_id, "reviewer": request.state.client,
               "model_version": pred["model_version"], "decision": pred["decision"],
               "predicted_category": pred["category"] or pred["suggestion"],
               "predicted_priority": pred["priority"],
               "correct_category": f.correct_category, "correct_priority": f.correct_priority,
               # already PII-masked by prepare_text; comments are masked the same way
               "prepared_text": pred["prepared_text"],
               "comment": prepare_text(f.comment) if f.comment else None}
        for fld, pred_v, true_v in (("category", rec["predicted_category"], f.correct_category),
                                    ("priority", rec["predicted_priority"], f.correct_priority)):
            if true_v is not None:
                metrics.feedback.labels(fld, str(pred_v == true_v).lower()).inc()
        settings.feedback_file.parent.mkdir(parents=True, exist_ok=True)
        with open(settings.feedback_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {"stored": True, "request_id": f.request_id}

    @app.get("/metrics", dependencies=[Depends(require("monitor"))])
    async def prom():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    app.state.metrics = metrics
    return app


def build_from_env() -> FastAPI:
    """Production entry point: registry -> verified model files -> API."""
    from .predictor import OnnxBackend
    from .registry import load_version, verify

    settings = Settings.from_env()
    if not settings.api_keys:
        raise RuntimeError("KTC_API_KEYS is empty: refusing to start without authentication")
    mv = load_version(os.getenv("KTC_REGISTRY", "models/registry.json"), os.getenv("KTC_MODEL_VERSION"))

    def loader() -> TicketClassifier:
        verify(mv)
        return TicketClassifier(OnnxBackend(mv.path), mv.policy)

    info = {"source": mv.source, "release_metrics": mv.metrics}
    return create_app(None, mv.version, settings, info, loader=loader)


if os.getenv("KTC_REGISTRY") or os.getenv("KTC_API_KEYS"):
    app = build_from_env()
