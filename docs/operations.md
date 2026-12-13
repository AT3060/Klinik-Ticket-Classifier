# Operations: API, security, logging, monitoring, feedback, failures

## Endpoints

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/health` | – | liveness (process up) |
| GET | `/ready` | – | readiness (model loaded and checksum verified); 503 while loading |
| POST | `/v1/classify` | classify | one ticket → decision, category, probabilities, priority + deciding rule |
| POST | `/v1/classify/batch` | classify | up to `KTC_MAX_BATCH` tickets |
| POST | `/v1/feedback` | feedback | correct category and/or priority for an earlier `request_id` |
| GET | `/v1/model` | monitor | active model version, thresholds, release metrics |
| GET | `/metrics` | monitor | Prometheus metrics |

Every response carries `X-Request-ID` (taken from the request if valid, otherwise generated).

## Input validation and error handling

| Situation | Response |
|---|---|
| missing or wrong field type, empty or whitespace-only text, NUL byte, invalid `ticket_id` | 422 with field names and reasons, **without echoing the input** (FastAPI's default would echo the ticket text) |
| text longer than `KTC_MAX_CHARS` (default 2,000) or batch larger than `KTC_MAX_BATCH` | 413 |
| text with nothing usable after preprocessing ("1234 !!!") | 200 with `decision: "invalid"` |
| no / invalid API key | 401; key without the role: 403 |
| more than `KTC_RATE_PER_MINUTE` requests from one key | 429 |
| all inference slots busy for `KTC_QUEUE_WAIT_S` | 503 (fast failure instead of an unbounded queue) |
| inference slower than `KTC_TIMEOUT_S` | 504; the slot is freed only when the model call really ends |
| model or runtime error | 500 "inference failed" (no stack trace or exception text in the response), counted in `ktc_failures_total{reason="model_error"}` |
| model not loaded yet | 503 |
| model file differs from the registered checksum | the service refuses to start |

All of these are covered by `tests/test_api.py` with a fake model (slow, failing, uncertain).

## Authentication and authorisation

- API keys with roles, from the environment: `KTC_API_KEYS="name:secret:role1+role2,..."`. Roles: `classify`,
  `feedback`, `monitor`, `admin` (all roles).
- Keys are stored as SHA-256 digests in memory and compared in constant time. Logs contain the key **name**,
  never the key.
- The service refuses to start without any key.
- In a hospital deployment, put the service behind the existing reverse proxy with TLS and replace static keys by
  the identity provider (OIDC client-credentials for the ticket system, user tokens for the review UI). The role
  check stays the same.

## Logging without personal or medical information

- Structured JSON lines on stdout: `request` (method, path, status, client name, latency) and `prediction`
  (request id, `text_sha` = first 12 hex chars of SHA-256 of the text, number of characters, decision, suggestion,
  confidence, priority, deciding rule, model version).
- **The ticket text is never logged**, neither raw nor masked; `tests/test_api.py::test_logs_contain_no_ticket_text`
  checks it with a ticket containing a name and a date of birth.
- Personal data is masked by `prepare_text` before the model sees the text. The feedback store keeps only the
  masked text (needed for retraining); comments are masked the same way.
- Rule-based masking misses names without a title ("Meier kann nicht drucken"). Before real tickets are processed,
  add a German NER model as a second masking layer and agree retention periods for `feedback.jsonl` with the data
  protection officer.

## Monitoring

Prometheus metrics (`/metrics`, role `monitor`):

| Metric | Watch for |
|---|---|
| `ktc_predictions_total{decision,category,priority,model_version}` | review rate per hour; a sudden rise means drift or a new kind of ticket |
| `ktc_confidence` (histogram) | the distribution shifting down after a model or data change |
| `ktc_feedback_total{field,agrees}` | agreement of human corrections with the model, the closest thing to live accuracy |
| `ktc_failures_total{reason}` | model_error, timeout, overloaded, validation, auth, rate_limit |
| `ktc_inference_seconds` (histogram), `ktc_inflight` | latency and saturation |
| `ktc_requests_total{endpoint,status}` | traffic and error rates |

Suggested alerts: any `model_error` in 5 minutes; review rate above twice its 7-day median for an hour; feedback
agreement on category below 85 % over the last 100 corrections; p95 inference latency above 1 s.

## Human feedback loop

1. The ticket system calls `/v1/classify` and stores the `request_id` with the ticket.
2. When a service-desk agent re-routes or re-prioritises a ticket, the ticket system sends
   `POST /v1/feedback {"request_id", "correct_category", "correct_priority"}`.
3. Feedback is appended to `feedback.jsonl` with the model version and masked text; `ktc_feedback_total` tracks
   agreement.
4. Before the next training round, corrections are reviewed, de-duplicated and added to the dataset with a new
   `source`; the test split stays fixed so versions remain comparable.

This loop is also the answer to confident errors, which a threshold cannot catch.

## Load and failure testing

```bash
export KTC_RATE_PER_MINUTE=1000000      # the rate limit would otherwise dominate the result
uvicorn ktc.api:app --port 8000 &
python scripts/loadtest.py --key <secret> --concurrency 1 4 8 16 32 --requests 300 --out results/loadtest.json
```

For each concurrency level the script reports throughput, p50/p95/p99 latency and every non-200 status. With the
default `KTC_MAX_CONCURRENCY=4`, 503 responses at high concurrency are expected (overload protection); any other
5xx is a bug. Run it on hardware comparable to production, with the real int8 model.
